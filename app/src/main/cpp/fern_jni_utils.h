// Fern · 无 JNI 依赖的 C++ 纯逻辑与小工具（可在宿主机/真机上做原生单测）
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace fern {

/**
 * 返回 s 开头完整 UTF-8 序列的字节数（末尾可能是被 token 切断的半个字符，留到下一次）。
 * 非法起始/续字节按 1 字节透传，保证流式解码不丢数据。
 */
inline size_t utf8_complete_len(std::string_view s) {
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

/** JSON 字符串转义（不含两侧引号；控制字符用 \\uXXXX）。 */
inline std::string json_escape(std::string_view in) {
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
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

/**
 * 进程内句柄表：自增且永不复用的句柄 id → shared_ptr<T>。
 * 卸载只 erase 句柄，已经拷贝出去的 shared_ptr 仍可安全完成进行中的调用（F-02）。
 */
template <typename T>
class HandleTable {
public:
    using Handle = std::int64_t;

    Handle insert(std::shared_ptr<T> value) {
        if (!value) return 0;
        const Handle id = next_.fetch_add(1);
        std::lock_guard<std::mutex> lock(mutex_);
        map_.emplace(id, std::move(value));
        return id;
    }

    std::shared_ptr<T> find(Handle handle) const {
        if (handle == 0) return nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = map_.find(handle);
        return it == map_.end() ? nullptr : it->second;
    }

    /** 摘除句柄并返回原持有者（不存在返回 nullptr）；最后一个引用释放时才销毁对象。 */
    std::shared_ptr<T> erase(Handle handle) {
        if (handle == 0) return nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = map_.find(handle);
        if (it == map_.end()) return nullptr;
        auto value = std::move(it->second);
        map_.erase(it);
        return value;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return map_.size();
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<Handle, std::shared_ptr<T>> map_;
    std::atomic<Handle> next_{1};
};

}  // namespace fern
