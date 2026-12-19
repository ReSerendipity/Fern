// Fern · llama.cpp JNI 桥接
// 职责：加载 GGUF 模型、应用聊天模板、流式生成（带取消）、释放资源。
// 说明：本文件只暴露最小必要接口，所有会话状态保存在 LlamaSession 中，
//       Kotlin 侧持有返回的 long 句柄并在 onCleared/onDestroy 时释放。

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"

#ifndef FERN_JNI_PREFIX
#define FERN_JNI_PREFIX Java_com_reserendipity_fern_engine_llama_LlamaNative_
#endif
#define FERN_JNI_CAT2(a, b) a##b
#define FERN_JNI_CAT(a, b) FERN_JNI_CAT2(a, b)
#define FERN_JNI_FN(name) FERN_JNI_CAT(FERN_JNI_PREFIX, name)

#ifndef FERN_LLAMA_SNAPDRAGON
#define FERN_LLAMA_SNAPDRAGON 0
#endif

#define LOG_TAG "FernLlama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct LlamaSession {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    std::mutex gen_mutex;          // 生成是独占的
    std::atomic<bool> cancel{false};
    std::string chat_template;     // 模型自带的 tokenizer.chat_template
    int n_ctx = 0;
    std::vector<ggml_backend_dev_t> devices;  // 传给 llama_model_params.devices 的 NULL 结尾数组
    std::string backend_label;     // 实际请求的设备：CPU / GPUOpenCL / HTP0
};

std::once_flag g_backend_once;

std::mutex g_error_mutex;
std::string g_last_error;

void set_last_error(const std::string & msg) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    g_last_error = msg;
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_last_error;
}

std::string jstring_to_std(JNIEnv * env, jstring s) {
    if (s == nullptr) return "";
    const char * c = env->GetStringUTFChars(s, nullptr);
    if (c == nullptr) return "";
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

void throw_illegal_state(JNIEnv * env, const std::string & msg) {
    set_last_error(msg);
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) {
        env->ThrowNew(cls, msg.c_str());
    }
}

// 取消回调：llama_process 内部检查，返回 true 时中止当前 decode
bool abort_callback(void * data) {
    auto * session = static_cast<LlamaSession *>(data);
    return session != nullptr && session->cancel.load();
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// 返回 s 开头完整 UTF-8 序列的字节数（末尾可能是被 token 切断的半个字符，留到下一次）
size_t utf8_complete_len(const std::string & s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if (c < 0x80) {
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
        }
        if (i + len > n) break;  // 不完整，等后续字节
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            i += 1;  // 非法起始字节：原样透传
            continue;
        }
        i += len;
    }
    return i;
}

void emit_bytes(JNIEnv * env, jobject sink, jmethodID on_token, const std::string & bytes) {
    if (bytes.empty() || sink == nullptr || on_token == nullptr) return;
    jbyteArray arr = env->NewByteArray(static_cast<jsize>(bytes.size()));
    if (arr == nullptr) return;
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(bytes.size()),
                           reinterpret_cast<const jbyte *>(bytes.data()));
    env->CallVoidMethod(sink, on_token, arr);
    env->DeleteLocalRef(arr);
}

std::string apply_chatml_fallback(const std::vector<std::string> & roles,
                                  const std::vector<std::string> & contents) {
    std::string out;
    for (size_t i = 0; i < roles.size(); ++i) {
        out += "<|im_start|>";
        out += roles[i];
        out += "\n";
        out += contents[i];
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
FERN_JNI_FN(loadModel)(
        JNIEnv * env, jobject /*thiz*/, jstring j_path, jint n_threads, jint n_ctx, jint n_batch,
        jint n_ubatch, jint gpu_layers, jstring j_device) {
    set_last_error("");
    std::string path = jstring_to_std(env, j_path);
    std::string device = jstring_to_std(env, j_device);
    if (device.empty()) device = "CPU";
#if FERN_LLAMA_SNAPDRAGON
    // Hexagon 后端在初始化时读取设备列表；必须在 llama_backend_init 之前设置
    if (device.rfind("HTP", 0) == 0 || device.rfind("htp", 0) == 0) {
        setenv("GGML_HEXAGON_DEVICES", device.c_str(), 1);
    }
#endif

    std::call_once(g_backend_once, []() {
        llama_backend_init();
        llama_log_set([](enum ggml_log_level level, const char * text, void * /*user*/) {
            if (level >= GGML_LOG_LEVEL_ERROR) LOGE("%s", text);
        }, nullptr);
    });

    LOGI("loadModel path=%s threads=%d n_ctx=%d n_batch=%d n_ubatch=%d gpu_layers=%d device=%s",
         path.c_str(), n_threads, n_ctx, n_batch, n_ubatch, gpu_layers, device.c_str());

    auto * session = new LlamaSession();
    session->n_ctx = n_ctx;
    session->backend_label = "CPU";

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu_layers;

#if FERN_LLAMA_SNAPDRAGON
    if (device != "CPU") {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(device.c_str());
        if (dev == nullptr) {
            delete session;
            throw_illegal_state(env, "加速设备不可用：" + device);
            return 0;
        }
        session->devices = {dev, nullptr};
        model_params.devices = session->devices.data();
        session->backend_label = device;
        model_params.n_gpu_layers = gpu_layers > 0 ? gpu_layers : 99;
    }
#else
    (void)device;
    (void)n_ubatch;
#endif

    llama_model * model = llama_model_load_from_file(path.c_str(), model_params);
    if (model == nullptr) {
        delete session;
        throw_illegal_state(env, "无法加载模型文件（文件损坏、格式不符、设备不可用或内存不足）");
        return 0;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(n_batch);
    ctx_params.n_ubatch = static_cast<uint32_t>(n_ubatch > 0 ? n_ubatch : n_batch);
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    ctx_params.no_perf = true;
    ctx_params.abort_callback = abort_callback;
    ctx_params.abort_callback_data = session;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        llama_model_free(model);
        delete session;
        throw_illegal_state(env, "无法创建推理上下文（上下文长度过大或内存不足）");
        return 0;
    }

    session->model = model;
    session->ctx = ctx;
    session->vocab = llama_model_get_vocab(model);
    session->n_ctx = static_cast<int>(llama_n_ctx(ctx));

    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl != nullptr) {
        session->chat_template = tmpl;
    }

    LOGI("loadModel ok, n_ctx=%d, hasTemplate=%d, backend=%s", session->n_ctx,
         session->chat_template.empty() ? 0 : 1, session->backend_label.c_str());
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT void JNICALL
FERN_JNI_FN(freeModel)(
        JNIEnv * /*env*/, jobject /*thiz*/, jlong handle) {
    if (handle == 0) return;
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    {
        std::lock_guard<std::mutex> lock(session->gen_mutex);
        if (session->ctx != nullptr) {
            llama_free(session->ctx);
            session->ctx = nullptr;
        }
        if (session->model != nullptr) {
            llama_model_free(session->model);
            session->model = nullptr;
        }
        session->vocab = nullptr;
    }
    delete session;
}

JNIEXPORT void JNICALL
FERN_JNI_FN(cancel)(
        JNIEnv * /*env*/, jobject /*thiz*/, jlong handle) {
    if (handle == 0) return;
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    session->cancel.store(true);
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(modelInfo)(
        JNIEnv * env, jobject /*thiz*/, jlong handle) {
    if (handle == 0) return env->NewStringUTF("{}");
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    if (session->model == nullptr) return env->NewStringUTF("{}");

    char desc[256] = {0};
    llama_model_desc(session->model, desc, sizeof(desc));
    const int n_ctx_train = llama_model_n_ctx_train(session->model);
    const int n_vocab = session->vocab != nullptr ? llama_vocab_n_tokens(session->vocab) : 0;

    std::string json = "{";
    json += "\"desc\":\"" + json_escape(desc) + "\",";
    json += "\"nCtx\":" + std::to_string(session->n_ctx) + ",";
    json += "\"nCtxTrain\":" + std::to_string(n_ctx_train) + ",";
    json += "\"nVocab\":" + std::to_string(n_vocab) + ",";
    json += "\"hasTemplate\":" + std::string(session->chat_template.empty() ? "false" : "true") + ",";
    json += "\"backend\":\"" + json_escape(session->backend_label) + "\"";
    json += "}";
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(buildPrompt)(
        JNIEnv * env, jobject /*thiz*/, jlong handle, jobjectArray j_roles, jobjectArray j_contents) {
    if (handle == 0) return env->NewStringUTF("");
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    if (session->model == nullptr) return env->NewStringUTF("");

    const jsize n = env->GetArrayLength(j_roles);
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    roles.reserve(static_cast<size_t>(n));
    contents.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto jr = reinterpret_cast<jstring>(env->GetObjectArrayElement(j_roles, i));
        auto jc = reinterpret_cast<jstring>(env->GetObjectArrayElement(j_contents, i));
        roles.push_back(jstring_to_std(env, jr));
        contents.push_back(jstring_to_std(env, jc));
        env->DeleteLocalRef(jr);
        env->DeleteLocalRef(jc);
    }

    std::vector<llama_chat_message> msgs(roles.size());
    for (size_t i = 0; i < roles.size(); ++i) {
        msgs[i].role = roles[i].c_str();
        msgs[i].content = contents[i].c_str();
    }

    std::string result;
    if (!session->chat_template.empty()) {
        int32_t need = llama_chat_apply_template(
                session->chat_template.c_str(), msgs.data(), msgs.size(), true, nullptr, 0);
        if (need > 0) {
            result.resize(static_cast<size_t>(need));
            int32_t rc = llama_chat_apply_template(
                    session->chat_template.c_str(), msgs.data(), msgs.size(), true, result.data(), need);
            if (rc <= 0) {
                result.clear();
            } else {
                result.resize(static_cast<size_t>(rc));
            }
        }
    }
    if (result.empty()) {
        result = apply_chatml_fallback(roles, contents);
    }

    // prompt 是完整 UTF-8 文本；用字节数组回传给 Kotlin，避免 NewStringUTF 对 4 字节字符的限制
    jbyteArray arr = env->NewByteArray(static_cast<jsize>(result.size()));
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(result.size()),
                           reinterpret_cast<const jbyte *>(result.data()));
    jclass str_cls = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(str_cls, "<init>", "([BLjava/lang/String;)V");
    jstring utf8 = env->NewStringUTF("UTF-8");
    auto out = reinterpret_cast<jstring>(env->NewObject(str_cls, ctor, arr, utf8));
    env->DeleteLocalRef(arr);
    env->DeleteLocalRef(utf8);
    return out;
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(generate)(
        JNIEnv * env, jobject /*thiz*/, jlong handle, jstring j_prompt,
        jint max_tokens, jfloat temperature, jfloat top_p, jint top_k,
        jfloat repeat_penalty, jobject sink) {
    if (handle == 0) {
        throw_illegal_state(env, "模型未加载");
        return nullptr;
    }
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    if (session->ctx == nullptr || session->vocab == nullptr) {
        throw_illegal_state(env, "模型未加载");
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(session->gen_mutex);
    session->cancel.store(false);

    const llama_vocab * vocab = session->vocab;
    std::string prompt = jstring_to_std(env, j_prompt);

    const auto t_start = std::chrono::steady_clock::now();

    // 每次生成都从干净的 KV 缓存开始（多轮对话由 Kotlin 侧拼完整 prompt）
    llama_memory_clear(llama_get_memory(session->ctx), true);

    int32_t n_prompt = -llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                       nullptr, 0, true, true);
    if (n_prompt <= 0) {
        throw_illegal_state(env, "提示词分词失败");
        return nullptr;
    }
    std::vector<llama_token> tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                       tokens.data(), n_prompt, true, true) < 0) {
        throw_illegal_state(env, "提示词分词失败");
        return nullptr;
    }

    // 上下文不足时从最前面截断（尽量保留最近的对话）
    const int32_t budget = session->n_ctx - max_tokens - 4;
    const int32_t room = std::max(64, std::min(budget, session->n_ctx - 16));
    if (static_cast<int32_t>(tokens.size()) > room) {
        const size_t drop = tokens.size() - static_cast<size_t>(room);
        tokens.erase(tokens.begin(), tokens.begin() + static_cast<long>(drop));
        LOGI("prompt truncated: dropped %zu tokens, keep %zu", drop, tokens.size());
    }
    const int32_t n_keep = static_cast<int32_t>(tokens.size());

    llama_batch_ext * batch = llama_batch_ext_init(session->ctx);
    if (batch == nullptr) {
        throw_illegal_state(env, "无法创建 batch");
        return nullptr;
    }

    int32_t pos = 0;
    for (int32_t i = 0; i < n_keep; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        llama_pos p = pos++;
        llama_batch_ext_set_pos(batch, idx, &p);
    }
    llama_batch_ext_set_output_logits(batch, n_keep - 1, true);

    if (llama_model_has_encoder(session->model)) {
        llama_batch_ext_free(batch);
        throw_illegal_state(env, "暂不支持 encoder-decoder 架构模型");
        return nullptr;
    }

    int32_t rc = llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        llama_batch_ext_free(batch);
        throw_illegal_state(env, "Prefill 失败（错误码 " + std::to_string(rc) + "）");
        return nullptr;
    }
    const auto t_prompt_done = std::chrono::steady_clock::now();

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * chain = llama_sampler_chain_init(sparams);
    if (repeat_penalty > 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab), 64, repeat_penalty, 0.0f, 0.0f));
    }
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
        if (top_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    jclass sink_cls = env->GetObjectClass(sink);
    jmethodID on_token = env->GetMethodID(sink_cls, "onToken", "([B)V");
    if (on_token == nullptr) {
        llama_sampler_free(chain);
        llama_batch_ext_free(batch);
        return nullptr;  // NoSuchMethodError 已挂起
    }

    int32_t generated = 0;
    bool cancelled = false;
    std::string pending;  // 还没凑成完整 UTF-8 字符的字节

    for (int32_t i = 0; i < max_tokens; ++i) {
        if (session->cancel.load()) {
            cancelled = true;
            break;
        }
        llama_token id = llama_sampler_sample(chain, session->ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        char buf[512];
        int32_t np = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (np < 0) {
            // 缓冲区不够大，按需扩容重试
            std::vector<char> big(static_cast<size_t>(-np));
            np = llama_token_to_piece(vocab, id, big.data(), static_cast<int32_t>(big.size()), 0, true);
            if (np > 0) pending.append(big.data(), static_cast<size_t>(np));
        } else if (np > 0) {
            pending.append(buf, static_cast<size_t>(np));
        }

        const size_t complete = utf8_complete_len(pending);
        if (complete > 0) {
            emit_bytes(env, sink, on_token, pending.substr(0, complete));
            pending.erase(0, complete);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                cancelled = true;
                break;
            }
        }

        ++generated;

        llama_batch_ext_clear(batch);
        int32_t idx = llama_batch_ext_add_token(batch, 0, id);
        llama_pos p = pos++;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, 0, true);
        rc = llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            LOGE("decode failed rc=%d at token %d", rc, i);
            break;
        }
    }

    if (!pending.empty()) {
        emit_bytes(env, sink, on_token, pending);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }

    llama_sampler_free(chain);
    llama_batch_ext_free(batch);

    const auto t_end = std::chrono::steady_clock::now();
    const double prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_done - t_start).count();
    const double gen_ms = std::chrono::duration<double, std::milli>(t_end - t_prompt_done).count();

    char stats[256];
    snprintf(stats, sizeof(stats),
             "{\"promptTokens\":%d,\"genTokens\":%d,\"promptMs\":%.0f,\"genMs\":%.0f,\"cancelled\":%s}",
             n_keep, generated, prompt_ms, gen_ms, cancelled ? "true" : "false");
    return env->NewStringUTF(stats);
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(lastError)(
        JNIEnv * env, jobject /*thiz*/) {
    std::string err = get_last_error();
    return env->NewStringUTF(err.c_str());
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(backendVersion)(
        JNIEnv * env, jobject /*thiz*/) {
    const char * v = llama_version();
    return env->NewStringUTF(v != nullptr ? v : "unknown");
}

}  // extern "C"