package com.reserendipity.fern.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.device.DeviceCapability
import com.reserendipity.fern.core.device.DeviceCapabilityDetector
import com.reserendipity.fern.engine.llama.LlamaNative
import com.reserendipity.fern.engine.mnn.MnnNative
import com.reserendipity.fern.engine.ncnn.NcnnNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class SettingsUiState(
    val capability: DeviceCapability,
    /** 原生引擎版本；null 表示仍在探测 */
    val llamaVersion: String? = null,
    val mnnVersion: String? = null,
    val ncnnVersion: String? = null,
)

/** 设置页状态：设备能力探测与原生引擎版本读取都收敛到 ViewModel，UI 不再直接依赖 Native/容器。 */
class SettingsViewModel(private val container: AppContainer) : ViewModel() {

    private val _state = MutableStateFlow(SettingsUiState(container.deviceCapability))
    val state: StateFlow<SettingsUiState> = _state.asStateFlow()

    val installed: StateFlow<List<InstalledModel>> = container.modelStore.installed

    init {
        refreshVersions()
    }

    /** 原生库版本读取可能触发 System.loadLibrary，放到 IO 线程。 */
    fun refreshVersions() {
        viewModelScope.launch {
            val llama = withContext(Dispatchers.IO) {
                runCatching { LlamaNative.backendVersion() }.getOrDefault("不可用")
            }
            val mnn = withContext(Dispatchers.IO) {
                runCatching { MnnNative.backendVersion() }.getOrDefault("不可用")
            }
            val ncnn = withContext(Dispatchers.IO) {
                runCatching { "ncnn " + NcnnNative.nativeVersion() }.getOrDefault("不可用")
            }
            _state.update {
                it.copy(llamaVersion = llama, mnnVersion = mnn, ncnnVersion = ncnn)
            }
        }
    }

    /** 重新探测设备能力（读取 /proc/cpuinfo、StatFs 等），在 IO 线程执行。 */
    fun refreshDevice() {
        viewModelScope.launch {
            val capability = withContext(Dispatchers.IO) {
                runCatching { DeviceCapabilityDetector.detect(container.appContext) }
                    .getOrDefault(_state.value.capability)
            }
            _state.update { it.copy(capability = capability) }
            refreshVersions()
        }
    }
}
