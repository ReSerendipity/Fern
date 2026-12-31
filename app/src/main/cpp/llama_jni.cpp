// Fern · llama.cpp JNI 桥接
// 职责：加载 GGUF 模型、应用聊天模板、流式生成（带取消）、释放资源。
//
// 生命周期（F-02）：原生会话保存在全局句柄表 g_sessions（shared_ptr）中，Kotlin 只持有 long 句柄。
//   - 句柄是自增 id（从 1 开始），不再是指针；卸载后 id 永不复用，stale 句柄调用退化为
//     no-op /「模型未加载」，消除并发 unload 下的 use-after-free。
//   - freeModel 只把句柄从表中摘除；进行中的 generate 仍持有 shared_ptr，最后一个引用释放时
//     由 ~LlamaSession 统一释放 llama_context / llama_model。
// 异常（F-01）：所有可能抛出 C++ 异常的 JNI 入口都包在 try/catch 中，统一转成 Java
//   IllegalStateException；C++ 异常穿透 JNI 边界会触发 std::terminate 直接杀进程。

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "fern_jni_text.h"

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

    // 由 shared_ptr 保证只在最后一个持有者（generate / cancel / freeModel 本地副本）释放时执行
    ~LlamaSession() {
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
        }
        vocab = nullptr;
    }
};

std::once_flag g_backend_once;

std::mutex g_error_mutex;
std::string g_last_error;

// 全局会话句柄表：id → shared_ptr<LlamaSession>
std::mutex g_sessions_mutex;
std::unordered_map<jlong, std::shared_ptr<LlamaSession>> g_sessions;
std::atomic<jlong> g_next_session_id{1};

std::shared_ptr<LlamaSession> find_session(jlong handle) {
    if (handle == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_sessions_mutex);
    auto it = g_sessions.find(handle);
    return it == g_sessions.end() ? nullptr : it->second;
}

void set_last_error(const std::string & msg) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    g_last_error = msg;
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_last_error;
}

std::string jstring_to_std(JNIEnv * env, jstring s) {
    return fern::jstring_to_utf8(env, s);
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

// generate 内的原生资源用 RAII 持有，任何异常/提前返回路径都不会泄漏
struct BatchGuard {
    llama_batch_ext * batch = nullptr;
    ~BatchGuard() {
        if (batch != nullptr) llama_batch_ext_free(batch);
    }
};

struct SamplerGuard {
    llama_sampler * chain = nullptr;
    ~SamplerGuard() {
        if (chain != nullptr) llama_sampler_free(chain);
    }
};

// JNI 边界异常兜底（F-01）
#define FERN_JNI_TRY try {
#define FERN_JNI_CATCH_THROW(env, ret) \
    } catch (const std::exception & e) { \
        throw_illegal_state((env), std::string("原生异常：") + e.what()); \
        return ret; \
    } catch (...) { \
        throw_illegal_state((env), "原生层未知异常"); \
        return ret; \
    }
#define FERN_JNI_CATCH_VOID(env) \
    } catch (const std::exception & e) { \
        set_last_error(std::string("原生异常：") + e.what()); \
        LOGE("jni exception: %s", e.what()); \
    } catch (...) { \
        set_last_error("原生层未知异常"); \
        LOGE("jni unknown exception"); \
    }

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
FERN_JNI_FN(loadModel)(
        JNIEnv * env, jobject /*thiz*/, jstring j_path, jint n_threads, jint n_ctx, jint n_batch,
        jint n_ubatch, jint gpu_layers, jstring j_device) {
    set_last_error("");
    FERN_JNI_TRY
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

    auto session = std::make_shared<LlamaSession>();
    session->n_ctx = n_ctx;
    session->backend_label = "CPU";

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu_layers;

#if FERN_LLAMA_SNAPDRAGON
    if (device != "CPU") {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(device.c_str());
        if (dev == nullptr) {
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
        throw_illegal_state(env, "无法加载模型文件（文件损坏、格式不符、设备不可用或内存不足）");
        return 0;
    }
    // 立即交给 session 持有：后续任何失败路径由 ~LlamaSession 释放 model
    session->model = model;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(n_batch);
    ctx_params.n_ubatch = static_cast<uint32_t>(n_ubatch > 0 ? n_ubatch : n_batch);
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    ctx_params.no_perf = true;
    ctx_params.abort_callback = abort_callback;
    ctx_params.abort_callback_data = session.get();

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        throw_illegal_state(env, "无法创建推理上下文（上下文长度过大或内存不足）");
        return 0;
    }
    session->ctx = ctx;
    session->vocab = llama_model_get_vocab(model);
    session->n_ctx = static_cast<int>(llama_n_ctx(ctx));

    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl != nullptr) {
        session->chat_template = tmpl;
    }

    LOGI("loadModel ok, n_ctx=%d, hasTemplate=%d, backend=%s", session->n_ctx,
         session->chat_template.empty() ? 0 : 1, session->backend_label.c_str());

    const jlong handle = g_next_session_id.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(g_sessions_mutex);
        g_sessions[handle] = session;
    }
    return handle;
    FERN_JNI_CATCH_THROW(env, 0)
}

JNIEXPORT void JNICALL
FERN_JNI_FN(freeModel)(
        JNIEnv * env, jobject /*thiz*/, jlong handle) {
    if (handle == 0) return;
    FERN_JNI_TRY
    std::shared_ptr<LlamaSession> session;
    {
        std::lock_guard<std::mutex> lock(g_sessions_mutex);
        auto it = g_sessions.find(handle);
        if (it != g_sessions.end()) {
            session = std::move(it->second);
            g_sessions.erase(it);
        }
    }
    // 若仍有进行中的 generate 持有 shared_ptr，原生上下文会延迟到最后一次引用释放时销毁
    LOGI("freeModel handle=%lld %s", static_cast<long long>(handle),
         session != nullptr ? "released" : "already freed");
    FERN_JNI_CATCH_VOID(env)
}

JNIEXPORT void JNICALL
FERN_JNI_FN(cancel)(
        JNIEnv * env, jobject /*thiz*/, jlong handle) {
    // 句柄已卸载时静默忽略（cancel 可能来自其他线程，不应抛异常打断调用方）
    auto session = find_session(handle);
    if (session == nullptr) return;
    session->cancel.store(true);
    (void) env;
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(modelInfo)(
        JNIEnv * env, jobject /*thiz*/, jlong handle) {
    FERN_JNI_TRY
    auto session = find_session(handle);
    if (session == nullptr || session->model == nullptr) return env->NewStringUTF("{}");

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
    FERN_JNI_CATCH_THROW(env, nullptr)
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(buildPrompt)(
        JNIEnv * env, jobject /*thiz*/, jlong handle, jobjectArray j_roles, jobjectArray j_contents) {
    FERN_JNI_TRY
    auto session = find_session(handle);
    if (session == nullptr || session->model == nullptr) return env->NewStringUTF("");
    if (j_roles == nullptr || j_contents == nullptr) return env->NewStringUTF("");

    const jsize n = std::min(env->GetArrayLength(j_roles), env->GetArrayLength(j_contents));
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    roles.reserve(static_cast<size_t>(n));
    contents.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto jr = reinterpret_cast<jstring>(env->GetObjectArrayElement(j_roles, i));
        auto jc = reinterpret_cast<jstring>(env->GetObjectArrayElement(j_contents, i));
        if (env->ExceptionCheck()) {  // 数组元素类型错误等：异常已挂起，直接返回
            env->DeleteLocalRef(jr);
            env->DeleteLocalRef(jc);
            return nullptr;
        }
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
    if (arr == nullptr) return nullptr;
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(result.size()),
                           reinterpret_cast<const jbyte *>(result.data()));
    jclass str_cls = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(str_cls, "<init>", "([BLjava/lang/String;)V");
    jstring utf8 = env->NewStringUTF("UTF-8");
    auto out = reinterpret_cast<jstring>(env->NewObject(str_cls, ctor, arr, utf8));
    env->DeleteLocalRef(arr);
    env->DeleteLocalRef(utf8);
    return out;
    FERN_JNI_CATCH_THROW(env, nullptr)
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(generate)(
        JNIEnv * env, jobject /*thiz*/, jlong handle, jstring j_prompt,
        jint max_tokens, jfloat temperature, jfloat top_p, jint top_k,
        jfloat repeat_penalty, jobject sink) {
    FERN_JNI_TRY
    // 参数取值范围兜底（F-14）：非法值会导致采样器异常或越界 decode
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > 8192) max_tokens = 8192;
    if (temperature < 0.0f) temperature = 0.0f;
    if (temperature > 2.0f) temperature = 2.0f;
    if (top_p <= 0.05f || top_p > 1.0f) top_p = 1.0f;
    if (top_k < 0) top_k = 0;
    if (top_k > 200) top_k = 200;
    if (repeat_penalty < 1.0f) repeat_penalty = 1.0f;
    if (repeat_penalty > 2.0f) repeat_penalty = 2.0f;

    auto session = find_session(handle);
    if (session == nullptr || session->ctx == nullptr || session->vocab == nullptr) {
        throw_illegal_state(env, "模型未加载");
        return nullptr;
    }
    if (sink == nullptr) {
        throw_illegal_state(env, "TokenSink 为空");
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
    const int32_t n_prompt_raw = static_cast<int32_t>(tokens.size());

    // 上下文不足时从最前面截断（正常路径由 Kotlin 侧按消息粒度预裁剪，这里只是兜底）
    bool truncated = false;
    const int32_t budget = session->n_ctx - max_tokens - 4;
    const int32_t room = std::max(64, std::min(budget, session->n_ctx - 16));
    if (static_cast<int32_t>(tokens.size()) > room) {
        size_t keep_begin = tokens.size() - static_cast<size_t>(room);
        // 截断点可能落在多字节 UTF-8 字符中间（字节回退 token）：继续向后跳，
        // 直到首个保留 token 的字节不再以 UTF-8 续字节（10xxxxxx）开头
        while (keep_begin + 1 < tokens.size()) {
            char piece[64];
            int32_t np = llama_token_to_piece(vocab, tokens[keep_begin], piece,
                                              static_cast<int32_t>(sizeof(piece)), 0, true);
            if (np <= 0) break;
            if ((static_cast<unsigned char>(piece[0]) & 0xC0) != 0x80) break;
            ++keep_begin;
        }
        const size_t drop = keep_begin;
        tokens.erase(tokens.begin(), tokens.begin() + static_cast<long>(drop));
        truncated = true;
        LOGI("prompt truncated: dropped %zu tokens, keep %zu (raw=%d)", drop, tokens.size(),
             n_prompt_raw);
    }
    const int32_t n_keep = static_cast<int32_t>(tokens.size());

    BatchGuard batch_guard;
    batch_guard.batch = llama_batch_ext_init(session->ctx);
    llama_batch_ext * batch = batch_guard.batch;
    if (batch == nullptr) {
        throw_illegal_state(env, "无法创建 batch");
        return nullptr;
    }

    if (llama_model_has_encoder(session->model)) {
        throw_illegal_state(env, "暂不支持 encoder-decoder 架构模型");
        return nullptr;
    }

    // 预填充必须按 llama_n_batch(ctx) 分块：llama_batch_ext 的容量上限就是 n_batch（当前 512），
    // 一次性塞入超长 prompt 会让 add_token 返回负值并被静默忽略，最终没有任何 token 标记输出 logits，
    // 采样阶段 llama_sampler_sample 触发 ggml_abort 直接 SIGABRT（真机长 prompt 复现）。
    const int32_t n_batch = std::max(1, static_cast<int32_t>(llama_n_batch(session->ctx)));
    auto prefillCancelledStats = [&]() -> jstring {
        const auto t_cancel = std::chrono::steady_clock::now();
        const double prompt_ms_c =
                std::chrono::duration<double, std::milli>(t_cancel - t_start).count();
        char stats_c[320];
        snprintf(stats_c, sizeof(stats_c),
                 "{\"promptTokens\":%d,\"promptTokensRaw\":%d,\"genTokens\":0,"
                 "\"promptMs\":%.0f,\"genMs\":0,\"cancelled\":true,\"truncated\":%s}",
                 n_keep, n_prompt_raw, prompt_ms_c, truncated ? "true" : "false");
        return env->NewStringUTF(stats_c);
    };

    int32_t pos = 0;
    int32_t rc = 0;
    for (int32_t start = 0; start < n_keep; start += n_batch) {
        if (session->cancel.load()) {
            return prefillCancelledStats();
        }
        const int32_t end = std::min(n_keep, start + n_batch);
        llama_batch_ext_clear(batch);
        for (int32_t i = start; i < end; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
            if (idx < 0) {
                throw_illegal_state(env, "构建 prompt batch 失败（错误码 " + std::to_string(idx) + "）");
                return nullptr;
            }
            llama_pos p = pos++;
            if (!llama_batch_ext_set_pos(batch, idx, &p)) {
                throw_illegal_state(env, "设置 prompt 位置失败");
                return nullptr;
            }
            if (i == n_keep - 1) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        rc = llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            // 用户取消触发 abort_callback 时 llama_process 返回非 0：这是正常中止，不按错误处理
            if (session->cancel.load()) {
                return prefillCancelledStats();
            }
            throw_illegal_state(env, "Prefill 失败（错误码 " + std::to_string(rc) + "）");
            return nullptr;
        }
    }
    const auto t_prompt_done = std::chrono::steady_clock::now();

    SamplerGuard sampler_guard;
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    sampler_guard.chain = llama_sampler_chain_init(sparams);
    llama_sampler * chain = sampler_guard.chain;
    if (chain == nullptr) {
        throw_illegal_state(env, "无法创建采样器");
        return nullptr;
    }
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
        return nullptr;  // NoSuchMethodError 已挂起，RAII 负责释放 chain / batch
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
        if (idx < 0) {
            LOGE("decode batch add token failed rc=%d at token %d", idx, i);
            break;
        }
        llama_pos p = pos++;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, true);
        rc = llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            if (session->cancel.load()) {
                cancelled = true;
            } else {
                LOGE("decode failed rc=%d at token %d", rc, i);
            }
            break;
        }
    }

    if (!pending.empty()) {
        emit_bytes(env, sink, on_token, pending);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_done - t_start).count();
    const double gen_ms = std::chrono::duration<double, std::milli>(t_end - t_prompt_done).count();

    char stats[320];
    snprintf(stats, sizeof(stats),
             "{\"promptTokens\":%d,\"promptTokensRaw\":%d,\"genTokens\":%d,\"promptMs\":%.0f,"
             "\"genMs\":%.0f,\"cancelled\":%s,\"truncated\":%s}",
             n_keep, n_prompt_raw, generated, prompt_ms, gen_ms,
             cancelled ? "true" : "false", truncated ? "true" : "false");
    return env->NewStringUTF(stats);
    FERN_JNI_CATCH_THROW(env, nullptr)
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(lastError)(
        JNIEnv * env, jobject /*thiz*/) {
    FERN_JNI_TRY
    std::string err = get_last_error();
    return env->NewStringUTF(err.c_str());
    FERN_JNI_CATCH_THROW(env, nullptr)
}

JNIEXPORT jstring JNICALL
FERN_JNI_FN(backendVersion)(
        JNIEnv * env, jobject /*thiz*/) {
    FERN_JNI_TRY
    const char * v = llama_version();
    return env->NewStringUTF(v != nullptr ? v : "unknown");
    FERN_JNI_CATCH_THROW(env, nullptr)
}

}  // extern "C"
