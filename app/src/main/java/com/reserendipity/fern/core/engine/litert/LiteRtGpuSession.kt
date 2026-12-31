package com.reserendipity.fern.core.engine.litert

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer

/**
 * LiteRT 2.5.0 CompiledModel 的 GPU（OpenCL）会话封装。
 * 构造失败（无 OpenCL、模型编译失败等）会抛出异常并自行释放已创建的资源，
 * 由各引擎捕获后回退到 legacy Interpreter CPU 路径。
 */
internal class LiteRtGpuSession(context: Context?, modelPath: String) : AutoCloseable {

    private var envRef: Environment? = null
    private var modelRef: CompiledModel? = null
    private var inputList: List<TensorBuffer> = emptyList()
    private var outputList: List<TensorBuffer> = emptyList()
    private var nonCpuFull: Boolean = false

    val model: CompiledModel get() = modelRef ?: error("GPU 会话已释放")
    val inputs: List<TensorBuffer> get() = inputList
    val outputs: List<TensorBuffer> get() = outputList

    /** 全部节点是否都由非 CPU 加速器（OpenCL）执行。 */
    val fullyAccelerated: Boolean get() = nonCpuFull

    val runtimeLabel: String
        get() = if (nonCpuFull) {
            "LiteRT 2.5.0 · GPU（OpenCL 全加速）"
        } else {
            "LiteRT 2.5.0 · GPU（OpenCL，部分节点回退 CPU）"
        }

    init {
        val ctx = context ?: error("GPU 模式需要应用 Context")
        val env = Environment.create(ctx)
        envRef = env
        try {
            val opts = CompiledModel.Options(Accelerator.GPU, Accelerator.CPU).apply {
                gpuOptions = CompiledModel.GpuOptions(backend = CompiledModel.GpuOptions.Backend.OPENCL)
            }
            val m = CompiledModel.create(modelPath, opts, env)
            modelRef = m
            inputList = m.createInputBuffers()
            outputList = m.createOutputBuffers()
            nonCpuFull = runCatching { m.isNonCpuFullyAccelerated() }.getOrDefault(false)
        } catch (t: Throwable) {
            close()
            throw t
        }
    }

    override fun close() {
        inputList.forEach { runCatching { it.close() } }
        outputList.forEach { runCatching { it.close() } }
        inputList = emptyList()
        outputList = emptyList()
        modelRef?.let { runCatching { it.close() } }
        modelRef = null
        envRef?.let { runCatching { it.close() } }
        envRef = null
    }
}
