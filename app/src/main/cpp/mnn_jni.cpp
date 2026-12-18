// Fern · MNN（libllm）JNI 桥接
// 职责：加载 MNN 目录模型（config.json + llm.mnn + 权重 + tokenizer.mtok）、
//       用模型自带 chat template 套多轮对话、流式生成（可取消）、释放资源。
//
// 说明：
//  - 依赖 MNN 3.6.2 官方 Android prebuilt（jniLibs/arm64-v8a/libllm.so 等），
//    头文件在 third_party/mnn/include（Apache-2.0）。
//  - 生成走 Llm::response(ChatMessages, ostream, end_with, max_new_tokens)：
//    MNN 内部用 chat template 把整段历史渲染成 prompt，再按 token 解码并写入 ostream。
//  - 取消：MNN 的解码循环每步检查 mContext->status，为 USER_CANCEL 时立刻退出；
//    因此 cancel() 直接从另一个线程把 status 置为 USER_CANCEL 即可，
//    生成返回后原生侧会 reset() 并把状态恢复成 RUNNING，下一轮可正常继续。
//  - 流式：自定义 std::streambuf 按完整 UTF-8 字符切块回调 Kotlin TokenSink（ByteArray），
//    并过滤掉 MNN 在结束时写入的 end_with 标记。

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llm/llm.hpp"

#define LOG_TAG "FernMnn"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using MNN::Transformer::ChatMessages;
using MNN::Transformer::Llm;
using MNN::Transformer::LlmContext;
using MNN::Transformer::LlmStatus;

namespace {

// 生成结束时 MNN 会把 end_with 原样写进输出流；用带控制字符的独特标记，输出前剥离
constexpr char kEopMarker[] = "\x1e" "FERN_EOP" "\x1e";
constexpr size_t kEopLen = sizeof(kEopMarker) - 1;

struct MnnSession {
    Llm * llm = nullptr;
    std::mutex gen_mutex;          // 生成是独占的
    std::atomic<bool> cancel{false};
};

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

void throw_illegal_state(JNIEnv * env, const std::string & msg) {
    set_last_error(msg);
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) {
        env->ThrowNew(cls, msg.c_str());
    }
}

// jstring(UTF-16) → 标准 UTF-8（处理代理对，避免 GetStringUTFChars 的 modified UTF-8 破坏 emoji 等 4 字节字符）
std::string jstring_to_utf8(JNIEnv * env, jstring s) {
    if (s == nullptr) return "";
    const jsize n = env->GetStringLength(s);
    const jchar * chars = env->GetStringChars(s, nullptr);
    if (chars == nullptr) return "";
    std::string out;
    out.reserve(static_cast<size_t>(n) * 3);
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n) {
            const uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                ++i;
            }
        }
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(s, chars);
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

// 透传 MNN 输出的字节流：剥离 end_with 标记，只在完整 UTF-8 字符边界回调
class TokenStreamBuf : public std::streambuf {
public:
    using Emit = std::function<void(const char *, size_t)>;

    explicit TokenStreamBuf(Emit emit) : emit_(std::move(emit)) {}

    void finish() {
        flush(true);
    }

protected:
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            const char c = static_cast<char>(ch);
            feed(&c, 1);
        }
        return ch;
    }

    std::streamsize xsputn(const char * s, std::streamsize n) override {
        if (n > 0) feed(s, static_cast<size_t>(n));
        return n;
    }

private:
    void feed(const char * data, size_t len) {
        pending_.append(data, len);
        flush(false);
    }

    void flush(bool final) {
        // 1) 去掉完整出现的结束标记
        size_t pos = pending_.find(kEopMarker);
        while (pos != std::string::npos) {
            pending_.erase(pos, kEopLen);
            pos = pending_.find(kEopMarker);
        }
        if (pending_.empty()) return;

        // 2) 非结束态：若尾部可能是标记的前半截，先扣住不发
        size_t hold = 0;
        if (!final) {
            const size_t maxCheck = pending_.size() < kEopLen ? pending_.size() : kEopLen - 1;
            for (size_t m = 1; m <= maxCheck; ++m) {
                if (pending_.compare(pending_.size() - m, m, kEopMarker, m) == 0) {
                    hold = m;
                    break;
                }
            }
        }

        // 3) 只发完整的 UTF-8 字符
        const size_t usable = pending_.size() - hold;
        size_t emitLen = final ? usable : utf8_complete_len(pending_.substr(0, usable));
        if (emitLen > 0) {
            if (emit_) emit_(pending_.data(), emitLen);
            pending_.erase(0, emitLen);
        }
        if (final && !pending_.empty()) {
            if (emit_) emit_(pending_.data(), pending_.size());
            pending_.clear();
        }
    }

    Emit emit_;
    std::string pending_;
};

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_create(
        JNIEnv * env, jclass, jstring config_path, jstring override_json) {
    if (config_path == nullptr) {
        set_last_error("MNN config.json 路径为空");
        return 0;
    }
    const std::string path = jstring_to_utf8(env, config_path);
    const std::string cfg = jstring_to_utf8(env, override_json);
    if (path.empty()) {
        set_last_error("MNN config.json 路径为空");
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    Llm * llm = nullptr;
    try {
        llm = Llm::createLLM(path);
        if (llm == nullptr) {
            set_last_error("MNN createLLM 失败：" + path);
            return 0;
        }
        if (!cfg.empty()) {
            llm->set_config(cfg);
        }
        if (!llm->load()) {
            set_last_error("MNN 模型加载失败（config.json / llm.mnn / 权重 / tokenizer 不完整，或内存不足）：" + path);
            delete llm;
            return 0;
        }
        const auto * ctx = llm->getContext();
        if (ctx == nullptr || ctx->status == LlmStatus::NOT_LOADED) {
            set_last_error("MNN load() 返回后仍处于 NOT_LOADED 状态");
            delete llm;
            return 0;
        }
    } catch (const std::exception & e) {
        set_last_error(std::string("MNN 加载异常：") + e.what());
        if (llm != nullptr) {
            try { delete llm; } catch (...) {}
        }
        return 0;
    } catch (...) {
        set_last_error("MNN 加载异常（未知错误）");
        if (llm != nullptr) {
            try { delete llm; } catch (...) {}
        }
        return 0;
    }

    auto * session = new MnnSession();
    session->llm = llm;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
    LOGI("MNN model loaded in %lld ms: %s", static_cast<long long>(ms), path.c_str());
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_free(JNIEnv *, jclass, jlong handle) {
    auto * session = reinterpret_cast<MnnSession *>(handle);
    if (session == nullptr) return;
    {
        std::lock_guard<std::mutex> lock(session->gen_mutex);
        if (session->llm != nullptr) {
            try {
                delete session->llm;
            } catch (...) {
                LOGE("delete Llm threw");
            }
            session->llm = nullptr;
        }
    }
    delete session;
}

JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_cancel(JNIEnv *, jclass, jlong handle) {
    auto * session = reinterpret_cast<MnnSession *>(handle);
    if (session == nullptr || session->llm == nullptr) return;
    session->cancel.store(true);
    // MNN 解码循环每步检查 context->status，置 USER_CANCEL 即可在当前 token 后退出
    auto * ctx = const_cast<LlmContext *>(session->llm->getContext());
    if (ctx != nullptr) {
        ctx->status = LlmStatus::USER_CANCEL;
    }
}

JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_reset(JNIEnv *, jclass, jlong handle) {
    auto * session = reinterpret_cast<MnnSession *>(handle);
    if (session == nullptr || session->llm == nullptr) return;
    std::lock_guard<std::mutex> lock(session->gen_mutex);
    session->cancel.store(false);
    try {
        session->llm->reset();
    } catch (...) {
        LOGE("reset threw");
    }
    auto * ctx = const_cast<LlmContext *>(session->llm->getContext());
    if (ctx != nullptr && ctx->status != LlmStatus::NOT_LOADED) {
        ctx->status = LlmStatus::RUNNING;
    }
}

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_generate(
        JNIEnv * env, jclass, jlong handle, jobjectArray roles, jobjectArray contents,
        jint max_tokens, jobject sink) {
    auto * session = reinterpret_cast<MnnSession *>(handle);
    if (session == nullptr || session->llm == nullptr) {
        throw_illegal_state(env, "MNN 模型未加载");
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(session->gen_mutex);
    Llm * llm = session->llm;
    auto * ctx = const_cast<LlmContext *>(llm->getContext());
    if (ctx == nullptr) {
        throw_illegal_state(env, "MNN 上下文为空");
        return nullptr;
    }
    session->cancel.store(false);

    // 上一轮被取消 / 超时 / 出错后状态是终态，先 reset() 并恢复 RUNNING 才能继续对话
    if (ctx->status == LlmStatus::USER_CANCEL || ctx->status == LlmStatus::TIMEOUT ||
        ctx->status == LlmStatus::INTERNAL_ERROR) {
        try {
            llm->reset();
        } catch (...) {
        }
        ctx->status = LlmStatus::RUNNING;
    }

    ChatMessages messages;
    const jsize n = roles != nullptr ? env->GetArrayLength(roles) : 0;
    const jsize cn = contents != nullptr ? env->GetArrayLength(contents) : 0;
    const jsize count = n < cn ? n : cn;
    for (jsize i = 0; i < count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(roles, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(contents, i));
        std::string r = jstring_to_utf8(env, role);
        std::string c = jstring_to_utf8(env, content);
        if (role != nullptr) env->DeleteLocalRef(role);
        if (content != nullptr) env->DeleteLocalRef(content);
        if (r.empty() || c.empty()) continue;
        messages.emplace_back(std::move(r), std::move(c));
    }
    if (messages.empty()) {
        throw_illegal_state(env, "MNN 对话消息为空");
        return nullptr;
    }

    if (sink == nullptr) {
        throw_illegal_state(env, "MNN TokenSink 为空");
        return nullptr;
    }
    jclass sink_cls = env->GetObjectClass(sink);
    jmethodID on_token = env->GetMethodID(sink_cls, "onToken", "([B)V");
    env->DeleteLocalRef(sink_cls);
    if (on_token == nullptr) {
        return nullptr;  // NoSuchMethodError 已挂起
    }

    bool sink_failed = false;
    TokenStreamBuf buf([&](const char * data, size_t len) {
        if (sink_failed || len == 0) return;
        auto arr = env->NewByteArray(static_cast<jsize>(len));
        if (arr == nullptr) {
            sink_failed = true;
            return;
        }
        env->SetByteArrayRegion(arr, 0, static_cast<jsize>(len),
                                reinterpret_cast<const jbyte *>(data));
        env->CallVoidMethod(sink, on_token, arr);
        env->DeleteLocalRef(arr);
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            sink_failed = true;
            // 回调失败时中止生成，避免继续白跑
            session->cancel.store(true);
            ctx->status = LlmStatus::USER_CANCEL;
        }
    });
    std::ostream os(&buf);

    const auto t0 = std::chrono::steady_clock::now();
    std::string error;
    bool threw = false;
    try {
        const int limit = max_tokens > 0 ? static_cast<int>(max_tokens) : 512;
        llm->response(messages, &os, kEopMarker, limit);
    } catch (const std::exception & e) {
        threw = true;
        error = std::string("MNN 生成异常：") + e.what();
    } catch (...) {
        threw = true;
        error = "MNN 生成异常（未知错误）";
    }
    buf.finish();
    os.flush();
    const auto wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

    const int status = static_cast<int>(ctx->status);
    const bool cancelled = (ctx->status == LlmStatus::USER_CANCEL) || session->cancel.load();
    const int prompt_tokens = ctx->prompt_len;
    const int gen_tokens = static_cast<int>(ctx->output_tokens.size());
    const long long prefill_ms = ctx->prefill_us / 1000;
    const long long decode_ms = ctx->decode_us / 1000;
    const long long ttfa_ms = ctx->ttfa_us / 1000;

    // 取消 / 错误后恢复到可继续对话的状态（reset 清掉半截 KV 与 history）
    if (ctx->status == LlmStatus::USER_CANCEL || ctx->status == LlmStatus::TIMEOUT ||
        ctx->status == LlmStatus::INTERNAL_ERROR) {
        try {
            llm->reset();
        } catch (...) {
        }
        ctx->status = LlmStatus::RUNNING;
    }

    if (threw) {
        if (ctx->status == LlmStatus::RUNNING) {
            try { llm->reset(); } catch (...) {}
        }
        throw_illegal_state(env, error);
        return nullptr;
    }

    const long long gen_ms = decode_ms > 0 ? decode_ms : wall_ms;
    char out[512];
    std::snprintf(out, sizeof(out),
                  "{\"promptTokens\":%d,\"genTokens\":%d,\"promptMs\":%lld,\"genMs\":%lld,"
                  "\"ttfaMs\":%lld,\"wallMs\":%lld,\"status\":%d,\"cancelled\":%s}",
                  prompt_tokens, gen_tokens, prefill_ms, gen_ms, ttfa_ms, wall_ms, status,
                  cancelled ? "true" : "false");
    LOGI("generate done: prompt=%d gen=%d prefill=%lldms decode=%lldms wall=%lldms status=%d cancelled=%d",
         prompt_tokens, gen_tokens, prefill_ms, decode_ms, wall_ms, status, cancelled ? 1 : 0);
    return env->NewStringUTF(out);
}

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_lastError(JNIEnv * env, jclass) {
    return env->NewStringUTF(get_last_error().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_mnn_MnnNative_backendVersion(JNIEnv * env, jclass) {
    return env->NewStringUTF("MNN 3.6.2");
}

}  // extern "C"