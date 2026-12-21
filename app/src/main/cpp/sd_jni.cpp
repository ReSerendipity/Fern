// Fern · stable-diffusion.cpp JNI 桥接
// 职责：加载文生图 GGUF 模型、执行 txt2img 生成（带进度回调）、释放资源。
// 说明：stable-diffusion.cpp 以静态库方式链接进本 .so（third_party/stable-diffusion/lib/arm64-v8a），
//       Kotlin 侧 SdEngine 持有返回的 long 句柄并在 onCleared / 切换模型时释放。

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "stable-diffusion.h"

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
    if (s == nullptr) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    if (c == nullptr) return "";
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

void throw_illegal_state(JNIEnv* env, const std::string& msg) {
    set_last_error(msg);
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) {
        env->ThrowNew(cls, msg.c_str());
    }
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
    params.n_threads = threads > 0 ? threads : sd_get_num_physical_cores();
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
    LOGI("nativeLoad ok: %s (%lld ms, threads=%d)", path.c_str(), static_cast<long long>(ms), params.n_threads);
    return reinterpret_cast<jlong>(ctx);
}

extern "C" JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeFree(
        JNIEnv* env, jclass /*clazz*/, jlong handle) {
    clear_progress_listener(env);
    if (handle == 0) return;
    auto* ctx = reinterpret_cast<sd_ctx_t*>(handle);
    free_sd_ctx(ctx);
    LOGI("nativeFree done");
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
    set_last_error("");
    if (handle == 0) {
        throw_illegal_state(env, "文生图模型尚未加载");
        return nullptr;
    }
    auto* ctx = reinterpret_cast<sd_ctx_t*>(handle);
    std::string promptStr = jstring_to_std(env, prompt);
    std::string negStr = jstring_to_std(env, negativePrompt);
    std::string methodStr = jstring_to_std(env, sampleMethod);
    std::string schedulerStr = jstring_to_std(env, scheduler);
    if (promptStr.empty()) {
        throw_illegal_state(env, "提示词不能为空");
        return nullptr;
    }

    sd_img_gen_params_t gen;
    sd_img_gen_params_init(&gen);
    gen.prompt = promptStr.c_str();
    gen.negative_prompt = negStr.c_str();
    gen.width = width;
    gen.height = height;
    gen.seed = seed;
    gen.batch_count = 1;
    gen.clip_skip = -1;
    gen.sample_params.sample_steps = steps;
    gen.sample_params.guidance.txt_cfg = cfgScale;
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
    sd_image_t* images = generate_image(ctx, &gen);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
    clear_progress_listener(env);

    if (images == nullptr) {
        std::string err = get_last_error();
        if (err.empty()) err = "文生图生成失败";
        throw_illegal_state(env, err);
        return nullptr;
    }
    sd_image_t img = images[0];
    if (img.data == nullptr || img.width == 0 || img.height == 0) {
        free(images[0].data);
        free(images);
        throw_illegal_state(env, "文生图返回空图像");
        return nullptr;
    }

    if (img.channel != 3 && img.channel != 4) {
        free(images[0].data);
        free(images);
        throw_illegal_state(env, "不支持的输出通道数");
        return nullptr;
    }

    int w = static_cast<int>(img.width);
    int h = static_cast<int>(img.height);
    jclass bitmapCls = env->FindClass("android/graphics/Bitmap");
    jclass configCls = env->FindClass("android/graphics/Bitmap$Config");
    jmethodID createBitmap = env->GetStaticMethodID(
            bitmapCls, "createBitmap", "([IIILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;");
    jfieldID argb8888 = env->GetStaticFieldID(configCls, "ARGB_8888", "Landroid/graphics/Bitmap$Config;");
    jobject config = env->GetStaticObjectField(configCls, argb8888);
    jintArray pixels = env->NewIntArray(w * h);
    if (pixels == nullptr) {
        free(images[0].data);
        free(images);
        return nullptr;
    }
    std::vector<jint> argb(static_cast<size_t>(w) * static_cast<size_t>(h));
    const uint8_t* p = img.data;
    const int ch = static_cast<int>(img.channel);
    for (int i = 0; i < w * h; ++i) {
        uint8_t r = p[i * ch];
        uint8_t g = p[i * ch + 1];
        uint8_t b = p[i * ch + 2];
        argb[static_cast<size_t>(i)] = static_cast<jint>(0xFF000000u | (static_cast<uint32_t>(r) << 16) |
                                                         (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b));
    }
    env->SetIntArrayRegion(pixels, 0, w * h, argb.data());
    jobject bitmap = env->CallStaticObjectMethod(bitmapCls, createBitmap, pixels, w, h, config);
    env->DeleteLocalRef(pixels);
    env->DeleteLocalRef(configCls);
    env->DeleteLocalRef(bitmapCls);

    free(images[0].data);
    free(images);
    LOGI("nativeGenerate ok: %dx%d %d steps cfg=%.2f seed=%lld (%lld ms)", w, h, steps,
         static_cast<double>(cfgScale), static_cast<long long>(seed), static_cast<long long>(ms));
    return bitmap;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeLastError(
        JNIEnv* env, jclass /*clazz*/) {
    return env->NewStringUTF(get_last_error().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeVersion(
        JNIEnv* env, jclass /*clazz*/) {
    const char* v = sd_version();
    return env->NewStringUTF(v != nullptr ? v : "");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeSystemInfo(
        JNIEnv* env, jclass /*clazz*/) {
    const char* info = sd_get_system_info();
    return env->NewStringUTF(info != nullptr ? info : "");
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reserendipity_fern_engine_sd_SdNative_nativeNumPhysicalCores(
        JNIEnv* /*env*/, jclass /*clazz*/) {
    return static_cast<jint>(sd_get_num_physical_cores());
}