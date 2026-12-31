// Fern · JNI 字符串转换公共实现
//
// jstring 在 JVM 内部是 UTF-16；JNI 的 GetStringUTFChars 返回的是 modified UTF-8
// （U+10000 以上的增补字符会被编码成两段 3 字节的代理对），直接传给需要标准 UTF-8 的
// 原生库（llama.cpp 的 tokenizer / chat template、stable-diffusion 的 prompt、ncnn 路径等）
// 会破坏 emoji、生僻字等字符。这里统一按 UTF-16 → 标准 UTF-8 转换。

#pragma once

#include <jni.h>

#include <cstdint>
#include <string>

namespace fern {

inline std::string jstring_to_utf8(JNIEnv * env, jstring s) {
    if (env == nullptr || s == nullptr) return std::string();
    const jsize n = env->GetStringLength(s);
    const jchar * chars = env->GetStringChars(s, nullptr);
    if (chars == nullptr) return std::string();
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

}  // namespace fern
