// Fern · stable-diffusion.cpp JNI 桥接
// 职责：加载文生图 GGUF 模型、执行 txt2img 生成（带进度回调）、释放资源。
// 说明：stable-diffusion.cpp 以静态库方式链接进本 .so（third_party/stable-diffusion/lib/arm64-v8a），
//       Kotlin 侧 SdEngine 持有返回的 long 句柄并在 onCleared / 切换模型时释放。
// 异常（F-01）：所有 JNI 入口统一 try/catch，C++ 异常不穿透 JNI 边界。
// 参数（F-14）：width/height/steps/cfgScale 在原生侧兜底钳制，非法值不会传进采样器。

#include <jni.h>
#include <android/log.h>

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

#include "stable-diffusion.h"
#include "fern_jni_text.h"

#define LOG_TAG "FernSd"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_vm = nullptr;

std::mutex g_error_mutex;
std::string g_last_error;

void set_last_error(const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    g_last_error = msg;
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_last_error;
}

std::string jstring_to_std(JNIEnv* env, jstring s) {
    return fern::jstring_to_utf8(env, s);
}

void throw_illegal_state(JNIEnv* env, const std::string& msg) {
    set_last_error(msg);
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) {
        env->ThrowNew(cls, msg.c_str());
    }
}

// progress 回调与句柄表共用：原生 ctx 用自增 id 标识，free 只摘除句柄，
// 进行中的 nativeGenerate 持有 shared_ptr，最后一个引用释放时统一 free_sd_ctx（F-02 同款范式）。
struct SdContextOwner {
    sd_ctx_t* ctx = nullptr;
    ~SdContextOwner() {
        if (ctx != nullptr) {
            free_sd_ctx(ctx);
            ctx = nullptr;
        }
    }
};

struct SdHandle {
    std::shared_ptr<SdContextOwner> owner;
    std::mutex gen_mutex;  // 生成是独占的
};

// generate_image 返回的 sd_image_t*（batch_count=1）用 RAII 持有，异常路径也不会泄漏图像内存
struct SdImageOwner {
    sd_image_t* images = nullptr;
    ~SdImageOwner() { reset(); }
    void reset() {
        if (images != nullptr) {
            if (images[0].data != nullptr) free(images[0].data);
            free(images);
            images = nullptr;
        }
    }
};

std::mutex g_handles_mutex;
std::unordered_map<jlong, std::shared_ptr<SdHandle>> g_handles;
std::atomic<jlong> g_next_handle_id{1};

std::shared_ptr<SdHandle> find_handle(jlong handle) {
    if (handle == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_handles_mutex);
    auto it = g_handles.find(handle);
    return it == g_handles.end() ? nullptr : it->second;
}

// 进度回调期间只有一个生成任务，用全局 listener 即可
std::mutex g_progress_mutex;
jobject g_progress_listener = nullptr;

void sd_log_callback(enum sd_log_level_t level, const char* text, void* /*data*/) {
    if (text == nullptr) return;
    if (level == SD_LOG_ERROR) {
        LOGE("%s", text);
        set_last_error(text);
    } else if (level == SD_LOG_WARN) {
        LOGW("%s", text);
    }
}

void sd_progress_callback(int step, int steps, float time, void* /*data*/) {
    std::lock_guard<std::mutex> lock(g_progress_mutex);
    if (g_progress_listener == nullptr || g_vm == nullptr) return;
    JNIEnv* env = nullptr;
    bool attached = false;
    jint rc = g_vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (rc == JNI_EDETACHED) {
        if (g_vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return;
        attached = true;
    } else if (rc != JNI_OK) {
        return;
    }
    jclass cls = env->GetObjectClass(g_progress_listener);
    if (cls != nullptr) {
        jmethodID mid = env->GetMethodID(cls, "onProgress", "(IIF)V");
        if (mid != nullptr) {
            env->CallVoidMethod(g_progress_listener, mid, step, steps, time);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        env->DeleteLocalRef(cls);
    }
    if (attached) g_vm->DetachCurrentThread();
}

void clear_progress_listener(JNIEnv* env) {
    std::lock_guard<std::mutex> lock(g_progress_mutex);
    if (g_progress_listener != nullptr) {
        env->DeleteGlobalRef(g_progress_listener);
        g_progress_listener = nullptr;
    }
}

// JNI 边界异常兜底（F-01）
#define FERN_JNI_TRY try {
#define FERN_JNI_CATCH_THROW(env, ret) \
    } catch (const std::exception& e) { \
        throw_illegal_state((env), std::string("文生图原生异常：") + e.what()); \
        return ret; \
    } catch (...) { \
        throw_illegal_state((env), "文生图原生层未知异常"); \
        return ret; \
    }
// 加载类入口沿用「返回 0 + last_error」约定，不抛 Java 异常
#define FERN_JNI_CATCH_LOAD0() \
    } catch (const std::exception& e) { \
        set_last_error(std::string("文生图加载异常：") + e.what()); \
        return 0; \
    } catch (...) { \
        set_last_error("文生图加载异常（未知错误）"); \
        return 0; \
    }
#define FERN_JNI_CATCH_VOID() \
    } catch (const std::exception& e) { \
        set_last_error(std::string("文生图原生异常：") + e.what()); \
        LOGE("jni exception: %s", e.what()); \
    } catch (...) { \
        set_last_error("文生图原生层未知异常"); \
        LOGE("jni unknown exception"); \
    }

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
    g_vm = vm;
    sd_set_log_callback(sd_log_callback, nullptr);
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeLoad(
        JNIEnv* env, jclass /*clazz*/, jstring modelPath, jint threads) {
    set_last_error("");
    FERN_JNI_TRY
    std::string path = jstring_to_std(env, modelPath);
    if (path.empty()) {
        set_last_error("模型路径为空");
        return 0;
    }
    // 模型加载期间不接收进度回调
    clear_progress_listener(env);

    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.model_path = path.c_str();
    int threadCount = threads <= 0 ? sd_get_num_physical_cores() : static_cast<int>(threads);
    if (threadCount < 1) threadCount = 1;
    if (threadCount > 16) threadCount = 16;
    params.n_threads = threadCount;
    // 仅 txt2img：只需 VAE 解码器；文本编码器参数在条件编码后释放，降低常驻内存
    params.vae_decode_only = true;
    params.free_params_immediately = true;
    params.enable_mmap = false;
    params.flash_attn = false;
    params.diffusion_flash_attn = false;

    auto begin = std::chrono::steady_clock::now();
    sd_ctx_t* ctx = new_sd_ctx(&params);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
    if (ctx == nullptr) {
        std::string err = get_last_error();
        if (err.empty()) err = "加载 stable-diffusion 模型失败（文件损坏或格式不受支持）";
        LOGE("nativeLoad failed: %s", err.c_str());
        set_last_error(err);
        return 0;
    }

    auto ctxOwner = std::make_shared<SdContextOwner>();
    ctxOwner->ctx = ctx;
    auto handleObj = std::make_shared<SdHandle>();
    handleObj->owner = std::move(ctxOwner);
    const jlong handle = g_next_handle_id.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(g_handles_mutex);
        g_handles[handle] = handleObj;
    }
    LOGI("nativeLoad ok: %s (%lld ms, threads=%d, handle=%lld)", path.c_str(),
         static_cast<long long>(ms), params.n_threads, static_cast<long long>(handle));
    return handle;
    FERN_JNI_CATCH_LOAD0()
}

extern "C" JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeFree(
        JNIEnv* env, jclass /*clazz*/, jlong handle) {
    FERN_JNI_TRY
    clear_progress_listener(env);
    if (handle == 0) return;
    std::shared_ptr<SdHandle> handleObj;
    {
        std::lock_guard<std::mutex> lock(g_handles_mutex);
        auto it = g_handles.find(handle);
        if (it != g_handles.end()) {
            handleObj = std::move(it->second);
            g_handles.erase(it);
        }
    }
    // 进行中的 nativeGenerate 持有 shared_ptr，free_sd_ctx 延迟到最后一次引用释放
    LOGI("nativeFree handle=%lld %s", static_cast<long long>(handle),
         handleObj != nullptr ? "released" : "already freed");
    FERN_JNI_CATCH_VOID()
}

extern "C" JNIEXPORT jobject JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeGenerate(
        JNIEnv* env, jclass /*clazz*/,
        jlong handle,
        jstring prompt, jstring negativePrompt,
        jint width, jint height,
        jint steps, jfloat cfgScale, jlong seed,
        jstring sampleMethod, jstring scheduler,
        jobject listener) {
    SdImageOwner imageOwner;
    FERN_JNI_TRY
    set_last_error("");
    auto handleObj = find_handle(handle);
    if (handleObj == nullptr || handleObj->owner == nullptr || handleObj->owner->ctx == nullptr) {
        throw_illegal_state(env, "文生图模型尚未加载");
        return nullptr;
    }
    // 生成独占：防止并发 generate / free 同时在同一个 ctx 上操作
    std::lock_guard<std::mutex> genLock(handleObj->gen_mutex);
    sd_ctx_t* ctx = handleObj->owner->ctx;

    std::string promptStr = jstring_to_std(env, prompt);
    std::string negStr = jstring_to_std(env, negativePrompt);
    std::string methodStr = jstring_to_std(env, sampleMethod);
    std::string schedulerStr = jstring_to_std(env, scheduler);
    if (promptStr.empty()) {
        throw_illegal_state(env, "提示词不能为空");
        return nullptr;
    }

    // 参数兜底钳制（F-14）：尺寸 64..1024 且为 64 的倍数（与 T2iConfig.SIZE_PRESETS 对齐），
    // 步数 1..50，CFG 0..20（NaN 回退默认值）
    int w = static_cast<int>(width);
    int h = static_cast<int>(height);
    if (w < 64) w = 64;
    if (w > 1024) w = 1024;
    if (h < 64) h = 64;
    if (h > 1024) h = 1024;
    w = (w / 64) * 64;
    h = (h / 64) * 64;
    int clampedSteps = static_cast<int>(steps);
    if (clampedSteps < 1) clampedSteps = 1;
    if (clampedSteps > 50) clampedSteps = 50;
    float clampedCfg = static_cast<float>(cfgScale);
    if (!(clampedCfg >= 0.0f)) clampedCfg = 7.0f;  // NaN 或负数
    if (clampedCfg > 20.0f) clampedCfg = 20.0f;

    sd_img_gen_params_t gen;
    sd_img_gen_params_init(&gen);
    gen.prompt = promptStr.c_str();
    gen.negative_prompt = negStr.c_str();
    gen.width = w;
    gen.height = h;
    gen.seed = seed;
    gen.batch_count = 1;
    gen.clip_skip = -1;
    gen.sample_params.sample_steps = clampedSteps;
    gen.sample_params.guidance.txt_cfg = clampedCfg;
    if (!methodStr.empty()) {
        gen.sample_params.sample_method = str_to_sample_method(methodStr.c_str());
        if (gen.sample_params.sample_method == SAMPLE_METHOD_COUNT) {
            gen.sample_params.sample_method = sd_get_default_sample_method(ctx);
        }
    } else {
        gen.sample_params.sample_method = sd_get_default_sample_method(ctx);
    }
    if (!schedulerStr.empty()) {
        gen.sample_params.scheduler = str_to_scheduler(schedulerStr.c_str());
        if (gen.sample_params.scheduler == SCHEDULER_COUNT) {
            gen.sample_params.scheduler = sd_get_default_scheduler(ctx, gen.sample_params.sample_method);
        }
    } else {
        gen.sample_params.scheduler = sd_get_default_scheduler(ctx, gen.sample_params.sample_method);
    }

    {
        std::lock_guard<std::mutex> lock(g_progress_mutex);
        if (g_progress_listener != nullptr) {
            env->DeleteGlobalRef(g_progress_listener);
            g_progress_listener = nullptr;
        }
        if (listener != nullptr) {
            g_progress_listener = env->NewGlobalRef(listener);
        }
    }
    sd_set_progress_callback(sd_progress_callback, nullptr);

    auto begin = std::chrono::steady_clock::now();
    imageOwner.images = generate_image(ctx, &gen);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
    clear_progress_listener(env);

    if (imageOwner.images == nullptr) {
        std::string err = get_last_error();
        if (err.empty()) err = "文生图生成失败";
        throw_illegal_state(env, err);
        return nullptr;
    }
    sd_image_t img = imageOwner.images[0];
    if (img.data == nullptr || img.width == 0 || img.height == 0) {
        throw_illegal_state(env, "文生图返回空图像");
        return nullptr;
    }

    if (img.channel != 3 && img.channel != 4) {
        throw_illegal_state(env, "不支持的输出通道数");
        return nullptr;
    }

    const int ow = static_cast<int>(img.width);
    const int oh = static_cast<int>(img.height);
    const long long pixelCount = static_cast<long long>(ow) * static_cast<long long>(oh);
    if (pixelCount <= 0 || pixelCount > 4096LL * 4096LL) {
        throw_illegal_state(env, "文生图输出尺寸异常");
        return nullptr;
    }
    jclass bitmapCls = env->FindClass("android/graphics/Bitmap");
    jclass configCls = env->FindClass("android/graphics/Bitmap$Config");
    jmethodID createBitmap = env->GetStaticMethodID(
            bitmapCls, "createBitmap", "([IIILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;");
    jfieldID argb8888 = env->GetStaticFieldID(configCls, "ARGB_8888", "Landroid/graphics/Bitmap$Config;");
    jobject config = env->GetStaticObjectField(configCls, argb8888);
    jintArray pixels = env->NewIntArray(static_cast<jsize>(pixelCount));
    if (pixels == nullptr) {
        return nullptr;  // OOM 已挂起
    }
    std::vector<jint> argb(static_cast<size_t>(pixelCount));
    const uint8_t* p = img.data;
    const int ch = static_cast<int>(img.channel);
    for (long long i = 0; i < pixelCount; ++i) {
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(ch);
        uint8_t r = p[base];
        uint8_t g = p[base + 1];
        uint8_t b = p[base + 2];
        argb[static_cast<size_t>(i)] = static_cast<jint>(0xFF000000u | (static_cast<uint32_t>(r) << 16) |
                                                         (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b));
    }
    env->SetIntArrayRegion(pixels, 0, static_cast<jsize>(pixelCount), argb.data());
    jobject bitmap = env->CallStaticObjectMethod(bitmapCls, createBitmap, pixels, ow, oh, config);
    env->DeleteLocalRef(pixels);
    env->DeleteLocalRef(configCls);
    env->DeleteLocalRef(bitmapCls);

    imageOwner.reset();  // 提前释放图像内存，不等函数返回
    LOGI("nativeGenerate ok: %dx%d %d steps cfg=%.2f seed=%lld (%lld ms)", ow, oh, clampedSteps,
         static_cast<double>(clampedCfg), static_cast<long long>(seed), static_cast<long long>(ms));
    return bitmap;
    FERN_JNI_CATCH_THROW(env, nullptr)
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeLastError(
        JNIEnv* env, jclass /*clazz*/) {
    FERN_JNI_TRY
    std::string err = get_last_error();
    return env->NewStringUTF(err.c_str());
    FERN_JNI_CATCH_THROW(env, nullptr)
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeVersion(
        JNIEnv* env, jclass /*clazz*/) {
    FERN_JNI_TRY
    const char* v = sd_version();
    return env->NewStringUTF(v != nullptr ? v : "");
    FERN_JNI_CATCH_THROW(env, nullptr)
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeSystemInfo(
        JNIEnv* env, jclass /*clazz*/) {
    FERN_JNI_TRY
    const char* info = sd_get_system_info();
    return env->NewStringUTF(info != nullptr ? info : "");
    FERN_JNI_CATCH_THROW(env, nullptr)
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeNumPhysicalCores(
        JNIEnv* env, jclass /*clazz*/) {
    FERN_JNI_TRY
    return static_cast<jint>(sd_get_num_physical_cores());
    FERN_JNI_CATCH_THROW(env, 0)
}
