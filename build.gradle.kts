// Fern · 端侧 AI 工具箱
// 根构建脚本：只声明插件版本，具体配置在 app/build.gradle.kts
plugins {
    id("com.android.application") version "8.10.1" apply false
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
    id("com.diffplug.spotless") version "8.12.0" apply false
    id("io.gitlab.arturbosch.detekt") version "1.23.8" apply false
}