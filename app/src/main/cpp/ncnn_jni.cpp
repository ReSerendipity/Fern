// Fern · ncnn 图像超分 JNI 桥接层
//
// 静态链接 ncnn 20261020 官方 Android Vulkan prebuilt（libncnn.a + libglslang.a），
// 面向 Real-ESRGAN 风格的 ncnn 超分网络：
//   输入 blob 名固定 "data"（RGB，[0,1]），输出 blob 名固定 "output"（RGB，[0,1]），
//   输出尺寸 = 输入尺寸 × scale（Real-ESRGAN x4plus anime 6B 为 ×4）。
//
// 计算流程：ARGB_8888 位图（RGBA 字节序）→ 分块（tile + padding 重叠，避免接缝）→
// ncnn 推理（Vulkan GPU 优先，失败自动回退 CPU）→ RGBA 输出缓冲。
// 线程模型：快照共享句柄后串行执行；cancel() 可在其他线程调用，在下一个 tile 前生效。

#include <jni.h>
#include <android/log.h>

#include <ncnn/c_api.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#define TAG "FernNcnn"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// ncnn 20261020 prebuilt 用比 NDK 27 更新的 libc++ 构建，glslang 引用了 NDK 27 libc++_shared.so
// 尚未导出的 std::__ndk1::__hash_memory(const void*, size_t)。这里补一个等价的确定性哈希实现
// （FNV-1a 64-bit），保证静态链接通过；同一进程内所有哈希表使用同一实现，语义正确。
extern "C" __attribute__((visibility("hidden"))) size_t fern_hash_memory_compat(const void* ptr, size_t len)
    asm("_ZNSt6__ndk113__hash_memoryEPKvm");
extern "C" __attribute__((visibility("hidden"))) size_t fern_hash_memory_compat(const void* ptr, size_t len) {
    const unsigned char* p = static_cast<const unsigned char*>(ptr);
    size_t h = static_cast<size_t>(1469598103934665603ULL);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<size_t>(p[i]);
        h *= static_cast<size_t>(1099511628211ULL);
    }
    return h;
}

namespace {

constexpr int kPad = 16;                     // tile 四周额外上下文（输入像素），覆盖网络感受野
constexpr int kMinTile = 64;
constexpr int kMaxTile = 1024;
constexpr long long kMaxInputPixels = 1024LL * 1024LL;
constexpr int kMaxOutputSide = 6144;

struct NcnnHandle {
    ncnn::Net net;
    int threads = 4;
    bool gpu = false;
    std::string gpu_name;
    std::string param_path;
    std::string bin_path;
    std::atomic<bool> cancel{false};
    std::mutex mutex;
};

std::mutex g_gpu_mutex;
bool g_gpu_probed = false;
int g_gpu_count = 0;
int g_gpu_index = -1;
std::string g_gpu_name;
std::string g_gpu_error;

std::mutex g_map_mutex;
std::unordered_map<long long, std::shared_ptr<NcnnHandle>> g_handles;
std::atomic<long long> g_next_id{1};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string to_utf8(JNIEnv* env, jstring s) {
    if (!s) return std::string();
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return std::string();
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

jstring from_utf8(JNIEnv* env, const std::string& s) {
    return env->NewStringUTF(s.c_str());
}

std::string error_json(const std::string& message) {
    return "{\"error\":\"" + json_escape(message) + "\"}";
}

// 探测 Vulkan GPU（只探测一次，实例常驻进程；不随单模型卸载销毁，避免重建设备）
std::string probe_gpu_locked() {
    if (g_gpu_probed) return g_gpu_error;
    g_gpu_probed = true;
    int ret = ncnn::create_gpu_instance();
    if (ret != 0) {
        g_gpu_error = "create_gpu_instance 返回 " + std::to_string(ret);
        g_gpu_count = 0;
        LOGE("probe_gpu: %s", g_gpu_error.c_str());
        return g_gpu_error;
    }
    g_gpu_count = ncnn::get_gpu_count();
    if (g_gpu_count <= 0) {
        g_gpu_error = "未发现支持 Vulkan 的 GPU";
        LOGE("probe_gpu: %s", g_gpu_error.c_str());
        return g_gpu_error;
    }
    int idx = ncnn::get_default_gpu_index();
    if (idx < 0 || idx >= g_gpu_count) idx = 0;
    const ncnn::VulkanDevice* dev = ncnn::get_gpu_device(idx);
    if (!dev || !dev->is_valid()) {
        g_gpu_count = 0;
        g_gpu_error = "Vulkan 设备初始化失败";
        LOGE("probe_gpu: %s", g_gpu_error.c_str());
        return g_gpu_error;
    }
    g_gpu_index = idx;
    const char* name = dev->info.device_name();
    g_gpu_name = name ? name : "Vulkan GPU";
    LOGI("probe_gpu: %s (count=%d)", g_gpu_name.c_str(), g_gpu_count);
    return g_gpu_error;  // 空串表示成功
}

std::shared_ptr<NcnnHandle> find_handle(jlong id) {
    std::lock_guard<std::mutex> lk(g_map_mutex);
    auto it = g_handles.find(static_cast<long long>(id));
    return it == g_handles.end() ? nullptr : it->second;
}

std::string load_impl(const std::string& param_path, const std::string& bin_path, int threads, bool prefer_gpu) {
    if (param_path.empty() || bin_path.empty()) return error_json("param / bin 路径为空");
    int clamped_threads = std::max(1, std::min(threads, 8));

    bool want_gpu = false;
    int gpu_idx = -1;
    std::string gpu_name;
    std::string gpu_error;
    if (prefer_gpu) {
        std::lock_guard<std::mutex> lk(g_gpu_mutex);
        gpu_error = probe_gpu_locked();
        if (gpu_error.empty() && g_gpu_count > 0 && g_gpu_index >= 0) {
            want_gpu = true;
            gpu_idx = g_gpu_index;
            gpu_name = g_gpu_name;
        }
    }

    auto handle = std::make_shared<NcnnHandle>();
    handle->threads = clamped_threads;
    handle->param_path = param_path;
    handle->bin_path = bin_path;

    auto t0 = std::chrono::steady_clock::now();
    auto try_load = [&](bool use_gpu, std::string& err) -> bool {
        handle->net.clear();
        handle->net.opt.num_threads = clamped_threads;
        handle->net.opt.lightmode = true;
        handle->net.opt.use_vulkan_compute = use_gpu;
        if (use_gpu) handle->net.set_vulkan_device(gpu_idx);
        int rp = handle->net.load_param(param_path.c_str());
        if (rp != 0) {
            err = "load_param 失败（" + param_path + "，code=" + std::to_string(rp) + "）";
            return false;
        }
        int rm = handle->net.load_model(bin_path.c_str());
        if (rm != 0) {
            err = "load_model 失败（" + bin_path + "，code=" + std::to_string(rm) + "）";
            return false;
        }
        return true;
    };

    std::string last_error;
    bool loaded = false;
    bool using_gpu = false;
    if (want_gpu) {
        if (try_load(true, last_error)) {
            loaded = true;
            using_gpu = true;
        } else {
            LOGE("vulkan load failed, fallback to cpu: %s", last_error.c_str());
            gpu_error = last_error;
        }
    }
    if (!loaded) {
        if (!try_load(false, last_error)) {
            handle->net.clear();
            return error_json(last_error.empty() ? "ncnn 模型加载失败" : last_error);
        }
        using_gpu = false;
    }

    handle->gpu = using_gpu;
    handle->gpu_name = using_gpu ? gpu_name : "";
    long long id = g_next_id.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(g_map_mutex);
        g_handles[id] = handle;
    }
    auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    LOGI("loaded id=%lld backend=%s gpu=%s threads=%d in %lld ms", id, using_gpu ? "vulkan" : "cpu",
         handle->gpu_name.c_str(), clamped_threads, static_cast<long long>(load_ms));

    std::string json = "{";
    json += "\"id\":" + std::to_string(id);
    json += ",\"backend\":\"" + std::string(using_gpu ? "vulkan" : "cpu") + "\"";
    json += ",\"gpuName\":\"" + json_escape(handle->gpu_name) + "\"";
    json += ",\"gpuError\":\"" + json_escape(gpu_error) + "\"";
    json += ",\"threads\":" + std::to_string(clamped_threads);
    json += ",\"loadMs\":" + std::to_string(static_cast<long long>(load_ms));
    json += ",\"version\":\"" + json_escape(ncnn_version() ? ncnn_version() : "") + "\"";
    json += "}";
    return json;
}

std::string upscale_impl(
    NcnnHandle* h,
    JNIEnv* env,
    jobject in_buf_obj,
    jobject out_buf_obj,
    jint width,
    jint height,
    jint scale,
    jint tile_size,
    jobject sink) {
    if (scale < 1 || scale > 4) return error_json("不支持的放大倍数：" + std::to_string(scale));
    if (width <= 0 || height <= 0) return error_json("图片尺寸无效");
    if (scale != 4) {
        // Real-ESRGAN 系列网络固定 ×4；不是 4 的输出尺寸与网络不符
        return error_json("该模型仅支持 ×4 超分（scale=4）");
    }
    if (static_cast<long long>(width) * height > kMaxInputPixels) {
        return error_json("输入图片像素超过上限（最长边 ≤ 1024 px）");
    }
    int out_w = width * scale;
    int out_h = height * scale;
    if (out_w > kMaxOutputSide || out_h > kMaxOutputSide) {
        return error_json("输出尺寸超过上限（≤ " + std::to_string(kMaxOutputSide) + " px）");
    }

    auto* in = static_cast<const unsigned char*>(env->GetDirectBufferAddress(in_buf_obj));
    auto* out = static_cast<unsigned char*>(env->GetDirectBufferAddress(out_buf_obj));
    jlong in_cap = env->GetDirectBufferCapacity(in_buf_obj);
    jlong out_cap = env->GetDirectBufferCapacity(out_buf_obj);
    if (!in || !out || in_cap < static_cast<jlong>(width) * height * 4 ||
        out_cap < static_cast<jlong>(out_w) * out_h * 4) {
        return error_json("像素缓冲区无效或容量不足（需 DirectByteBuffer）");
    }

    h->cancel.store(false);

    int tile = tile_size;
    if (tile <= 0) tile = 256;
    tile = std::max(kMinTile, std::min(kMaxTile, tile));
    int grid_w = (width + tile - 1) / tile;
    int grid_h = (height + tile - 1) / tile;
    int total_tiles = grid_w * grid_h;
    int done_tiles = 0;

    jmethodID sink_mid = nullptr;
    if (sink) {
        jclass sink_cls = env->GetObjectClass(sink);
        if (sink_cls) {
            sink_mid = env->GetMethodID(sink_cls, "onProgress", "(II)V");
            if (!sink_mid) env->ExceptionClear();
            env->DeleteLocalRef(sink_cls);
        }
    }
    auto report = [&]() {
        if (sink && sink_mid) {
            env->CallVoidMethod(sink, sink_mid, done_tiles, total_tiles);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    };
    report();

    auto t0 = std::chrono::steady_clock::now();
    std::vector<unsigned char> tile_rgba;
    const float norm_vals[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};

    for (int ty = 0; ty < grid_h; ++ty) {
        for (int tx = 0; tx < grid_w; ++tx) {
            if (h->cancel.load()) {
                std::string json = "{\"cancelled\":true";
                json += ",\"doneTiles\":" + std::to_string(done_tiles);
                json += ",\"totalTiles\":" + std::to_string(total_tiles) + "}";
                return json;
            }

            int sx = std::max(0, tx * tile - kPad);
            int sy = std::max(0, ty * tile - kPad);
            int ex = std::min(static_cast<int>(width), (tx + 1) * tile + kPad);
            int ey = std::min(static_cast<int>(height), (ty + 1) * tile + kPad);
            int tw = ex - sx;
            int th = ey - sy;

            const unsigned char* tile_in = in + (static_cast<size_t>(sy) * width + sx) * 4;
            ncnn::Mat in_mat = ncnn::Mat::from_pixels(tile_in, ncnn::Mat::PIXEL_RGBA2RGB, tw, th, width * 4);
            if (in_mat.empty()) return error_json("ncnn 输入矩阵构造失败");
            in_mat.substract_mean_normalize(nullptr, norm_vals);

            // ncnn 的 Extractor 是一次性的：每个 tile 必须新建，否则第二个 tile 会复用
            // 第一个 tile 已计算的 blob（输出尺寸/内容停留在第一个 tile）。
            ncnn::Extractor exr = h->net.create_extractor();
            exr.set_light_mode(true);
            int ri = exr.input("data", in_mat);
            if (ri != 0) return error_json("ncnn input(data) 失败，code=" + std::to_string(ri));

            ncnn::Mat out_mat;
            int ro = exr.extract("output", out_mat);
            if (ro != 0) return error_json("ncnn extract(output) 失败，code=" + std::to_string(ro));

            int tow = out_mat.w;
            int toh = out_mat.h;
            if (tow != tw * scale || toh != th * scale) {
                return error_json("输出尺寸异常：" + std::to_string(tow) + "x" + std::to_string(toh) +
                                  "，期望 " + std::to_string(tw * scale) + "x" + std::to_string(th * scale));
            }

            // 注意：ncnn 的 Mat::to_pixels 对 float32 矩阵按「已是 0..255」截断转换，不做
// [0,1]→[0,255] 缩放；Real-ESRGAN 输出是 [0,1] 浮点，因此这里手动 clamp 并 ×255 转 RGBA。
            if (out_mat.elemsize != 4 || out_mat.elempack != 1 || out_mat.c < 3) {
                return error_json("输出张量布局异常（期望 3 通道 float32 平面布局）");
            }
            tile_rgba.resize(static_cast<size_t>(tow) * toh * 4);
            const float* r_ch = out_mat.channel(0);
            const float* g_ch = out_mat.channel(1);
            const float* b_ch = out_mat.channel(2);
            const size_t pixel_count = static_cast<size_t>(tow) * toh;
            unsigned char* dst_px = tile_rgba.data();
            for (size_t i = 0; i < pixel_count; ++i) {
                const float r = std::min(std::max(r_ch[i], 0.0f), 1.0f);
                const float g = std::min(std::max(g_ch[i], 0.0f), 1.0f);
                const float b = std::min(std::max(b_ch[i], 0.0f), 1.0f);
                dst_px[i * 4 + 0] = static_cast<unsigned char>(r * 255.0f + 0.5f);
                dst_px[i * 4 + 1] = static_cast<unsigned char>(g * 255.0f + 0.5f);
                dst_px[i * 4 + 2] = static_cast<unsigned char>(b * 255.0f + 0.5f);
                dst_px[i * 4 + 3] = 255;
            }

            // 只把本次 tile 的核心区域（不含 padding）写回画布，避免重叠区重复覆盖
            int vx0 = tx * tile;
            int vy0 = ty * tile;
            int vx1 = std::min(static_cast<int>(width), (tx + 1) * tile);
            int vy1 = std::min(static_cast<int>(height), (ty + 1) * tile);
            int paste_w = (vx1 - vx0) * scale;
            int paste_h = (vy1 - vy0) * scale;
            int src_x = (vx0 - sx) * scale;
            int src_y = (vy0 - sy) * scale;
            int dst_x = vx0 * scale;
            int dst_y = vy0 * scale;
            for (int row = 0; row < paste_h; ++row) {
                const unsigned char* src =
                    tile_rgba.data() + (static_cast<size_t>(src_y + row) * tow + src_x) * 4;
                unsigned char* dst =
                    out + (static_cast<size_t>(dst_y + row) * out_w + dst_x) * 4;
                std::memcpy(dst, src, static_cast<size_t>(paste_w) * 4);
            }

            ++done_tiles;
            report();
        }
    }

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    LOGI("upscale done %dx%d -> %dx%d backend=%s tiles=%d in %lld ms", width, height, out_w, out_h,
         h->gpu ? "vulkan" : "cpu", total_tiles, static_cast<long long>(ms));

    std::string json = "{";
    json += "\"cancelled\":false";
    json += ",\"outWidth\":" + std::to_string(out_w);
    json += ",\"outHeight\":" + std::to_string(out_h);
    json += ",\"scale\":" + std::to_string(scale);
    json += ",\"tileSize\":" + std::to_string(tile);
    json += ",\"tiles\":" + std::to_string(total_tiles);
    json += ",\"tilesX\":" + std::to_string(grid_w);
    json += ",\"tilesY\":" + std::to_string(grid_h);
    json += ",\"inferenceMs\":" + std::to_string(static_cast<long long>(ms));
    json += ",\"backend\":\"" + std::string(h->gpu ? "vulkan" : "cpu") + "\"";
    json += "}";
    return json;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_ncnn_NcnnNative_nativeVersion(JNIEnv* env, jclass /*clazz*/) {
    return from_utf8(env, ncnn_version() ? ncnn_version() : "unknown");
}

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_ncnn_NcnnNative_nativeLoad(
    JNIEnv* env, jclass /*clazz*/, jstring param_path, jstring bin_path, jint threads, jboolean prefer_gpu) {
    try {
        std::string p = to_utf8(env, param_path);
        std::string b = to_utf8(env, bin_path);
        return from_utf8(env, load_impl(p, b, static_cast<int>(threads), prefer_gpu == JNI_TRUE));
    } catch (const std::exception& e) {
        return from_utf8(env, error_json(std::string("加载异常：") + e.what()));
    } catch (...) {
        return from_utf8(env, error_json("加载异常：未知错误"));
    }
}

JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_ncnn_NcnnNative_nativeFree(JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    std::shared_ptr<NcnnHandle> ptr;
    {
        std::lock_guard<std::mutex> lk(g_map_mutex);
        auto it = g_handles.find(static_cast<long long>(handle));
        if (it != g_handles.end()) {
            ptr = it->second;
            g_handles.erase(it);
        }
    }
    if (ptr) {
        std::lock_guard<std::mutex> lk(ptr->mutex);
        ptr->net.clear();
    }
}

JNIEXPORT void JNICALL
Java_com_reserendipity_fern_engine_ncnn_NcnnNative_nativeCancel(JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    auto h = find_handle(handle);
    if (h) h->cancel.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_reserendipity_fern_engine_ncnn_NcnnNative_nativeUpscale(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jobject in_buf,
    jobject out_buf,
    jint width,
    jint height,
    jint scale,
    jint tile_size,
    jobject sink) {
    try {
        auto h = find_handle(handle);
        if (!h) return from_utf8(env, error_json("模型句柄无效或已卸载"));
        std::lock_guard<std::mutex> lk(h->mutex);
        return from_utf8(env, upscale_impl(h.get(), env, in_buf, out_buf, width, height, scale, tile_size, sink));
    } catch (const std::exception& e) {
        return from_utf8(env, error_json(std::string("超分异常：") + e.what()));
    } catch (...) {
        return from_utf8(env, error_json("超分异常：未知错误"));
    }
}

}  // extern "C"