// Fern · C++ 纯逻辑原生单元测试（不依赖 JNI / Android 运行时，仅标准 C++17）
// 运行：使用 scripts/test-native.ps1 交叉编译并在 adb 设备上执行，或 -CompileOnly 仅编译。

#include "fern_jni_utils.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

std::string bytes(std::initializer_list<unsigned char> values) {
    std::string s;
    s.reserve(values.size());
    for (unsigned char c : values) s.push_back(static_cast<char>(c));
    return s;
}

void test_utf8_complete_len() {
    // 纯 ASCII：全部完整
    CHECK(fern::utf8_complete_len("hello") == 5);
    CHECK(fern::utf8_complete_len("") == 0);

    // 2/3/4 字节完整序列
    const std::string two = bytes({0xC3, 0xA9});                    // é
    const std::string three = bytes({0xE4, 0xBD, 0xA0});            // 你
    const std::string four = bytes({0xF0, 0x9F, 0x98, 0x80});       // 😀
    CHECK(fern::utf8_complete_len(two) == 2);
    CHECK(fern::utf8_complete_len(three) == 3);
    CHECK(fern::utf8_complete_len(four) == 4);

    // 末尾被截断：只返回前面完整字符的字节数
    CHECK(fern::utf8_complete_len("hi" + three) == 5);
    CHECK(fern::utf8_complete_len(three + three.substr(0, 1)) == 3);
    CHECK(fern::utf8_complete_len(three + three.substr(0, 2)) == 3);
    CHECK(fern::utf8_complete_len("a" + four.substr(0, 3)) == 1);
    CHECK(fern::utf8_complete_len(bytes({0xC3})) == 0);
    CHECK(fern::utf8_complete_len(bytes({0xE4, 0xBD})) == 0);

    // 非法续字节：原样透传 1 字节后继续（不会吞掉后面的 ASCII）
    const std::string bad = bytes({0xE4, 0x41, 0x42, 0x43});
    CHECK(fern::utf8_complete_len(bad) == 4);

    // 多字符混合：中文 + 英文 + emoji
    const std::string mixed = "A" + three + "B" + four + "C";
    CHECK(fern::utf8_complete_len(mixed) == mixed.size());
    CHECK(fern::utf8_complete_len(mixed + four.substr(0, 2)) == mixed.size());
}

void test_json_escape() {
    const std::string plain = "Fern 语音模型 0.6B";
    CHECK(fern::json_escape(plain) == plain);
    CHECK(fern::json_escape("") == "");
    CHECK(fern::json_escape("a\"b\\c") == "a\\\"b\\\\c");
    CHECK(fern::json_escape("line1\nline2\r\ttab") == "line1\\nline2\\r\\ttab");
    CHECK(fern::json_escape(std::string("x\x01y\x1fz", 5)) == "x\\u0001y\\u001fz");
    // 非 ASCII UTF-8 原样保留（JSON 允许 UTF-8），只转义控制字符与引号/反斜杠
    CHECK(fern::json_escape("你好") == "你好");
}

struct Dummy {
    int value = 0;
};

void test_handle_table() {
    fern::HandleTable<Dummy> table;
    CHECK(table.size() == 0);
    CHECK(table.find(0) == nullptr);
    CHECK(table.erase(0) == nullptr);

    auto first = std::make_shared<Dummy>();
    first->value = 7;
    const auto h1 = table.insert(first);
    CHECK(h1 != 0);
    CHECK(table.size() == 1);
    CHECK(table.find(h1) == first);
    CHECK(table.find(h1)->value == 7);

    std::weak_ptr<Dummy> weak = first;
    first.reset();
    // 表内仍持有，对象不会提前销毁
    CHECK(!weak.expired());
    auto found = table.find(h1);
    CHECK(found != nullptr && found->value == 7);

    // 摘除句柄：外部仍持有 shared_ptr 时对象保持存活；全部释放后才销毁
    auto erased = table.erase(h1);
    CHECK(erased == found);
    CHECK(table.find(h1) == nullptr);
    CHECK(table.size() == 0);
    found.reset();
    CHECK(!weak.expired());  // erased 仍持有
    erased.reset();
    CHECK(weak.expired());
    CHECK(table.erase(h1) == nullptr);  // 重复卸载安全

    // 句柄单调递增、不复用
    const auto h2 = table.insert(std::make_shared<Dummy>());
    CHECK(h2 > h1);
    CHECK(table.erase(h2) != nullptr);

    // 并发插入/查询/卸载：无丢失、无重复 id
    constexpr int kThreads = 8;
    constexpr int kPerThread = 200;
    std::vector<std::vector<fern::HandleTable<Dummy>::Handle>> ids(kThreads);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&table, &ids, t]() {
            for (int i = 0; i < kPerThread; ++i) {
                ids[t].push_back(table.insert(std::make_shared<Dummy>()));
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(table.size() == static_cast<size_t>(kThreads * kPerThread));
    std::set<fern::HandleTable<Dummy>::Handle> uniqueIds;
    for (const auto& list : ids) {
        for (auto id : list) {
            uniqueIds.insert(id);
            CHECK(table.find(id) != nullptr);
        }
    }
    CHECK(uniqueIds.size() == static_cast<size_t>(kThreads * kPerThread));
    for (const auto& list : ids) {
        for (auto id : list) CHECK(table.erase(id) != nullptr);
    }
    CHECK(table.size() == 0);
}

}  // namespace

int main() {
    try {
        test_utf8_complete_len();
        test_json_escape();
        test_handle_table();
    } catch (...) {
        std::printf("native tests aborted: unexpected exception\n");
        return 2;
    }
    if (g_failures == 0) {
        std::printf("native tests passed: utf8_complete_len, json_escape, HandleTable\n");
        return 0;
    }
    std::printf("native tests failed: %d check(s)\n", g_failures);
    return 1;
}
