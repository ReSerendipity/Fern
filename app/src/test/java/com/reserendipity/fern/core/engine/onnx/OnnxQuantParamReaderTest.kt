package com.reserendipity.fern.core.engine.onnx

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 纯 JVM 单元测试：从手工构造的 ONNX protobuf 中解析 int8 / uint8 输入输出的量化参数。 */
class OnnxQuantParamReaderTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun reads_dequantize_and_quantize_node_params() {
        val graph = ByteArrayOutputStream()
        // 初始值：x_scale FLOAT float_data=0.02；x_zp INT8 raw_data=-128；y_scale FLOAT raw_data=0.1；y_zp UINT8 int32_data=10
        fieldBytes(graph, 5, floatTensor("x_scale", 0.02f))
        fieldBytes(graph, 5, rawTensor("x_zp", dataType = 3, raw = byteArrayOf(0x80.toByte())))
        fieldBytes(graph, 5, floatTensorRaw("y_scale", 0.1f))
        fieldBytes(graph, 5, intDataTensor("y_zp", dataType = 2, value = 10))
        fieldBytes(graph, 1, node("DequantizeLinear", listOf("x", "x_scale", "x_zp"), listOf("xd")))
        fieldBytes(graph, 1, node("QuantizeLinear", listOf("m", "y_scale", "y_zp"), listOf("y")))

        val params = readModel(graph, inputName = "x", outputName = "y")
        assertEquals(0.02f, params.input!!.scale, 0f)
        assertEquals(-128, params.input!!.zeroPoint)
        assertEquals(0.1f, params.output!!.scale, 0f)
        assertEquals(10, params.output!!.zeroPoint)
    }

    @Test
    fun reads_graph_quantization_annotation_with_float16_scale() {
        val graph = ByteArrayOutputStream()
        // s = float16 2^-5 = 0.03125 → 位模式 0x2800；zp = int32 128
        fieldBytes(graph, 5, rawTensor("s", dataType = 10, raw = byteArrayOf(0x00, 0x28)))
        fieldBytes(graph, 5, intDataTensor("zp", dataType = 6, value = 128))
        fieldBytes(
            graph,
            14,
            tensorAnnotation(
                "x",
                mapOf("SCALE_TENSOR" to "s", "ZERO_POINT_TENSOR" to "zp"),
            ),
        )
        val params = readModel(graph, inputName = "x", outputName = "y")
        assertEquals(0.03125f, params.input!!.scale, 0f)
        assertEquals(128, params.input!!.zeroPoint)
        assertNull(params.output)
    }

    @Test
    fun reads_qlinear_conv_input_and_output_params() {
        val graph = ByteArrayOutputStream()
        fieldBytes(graph, 5, floatTensor("xs", 0.05f))
        fieldBytes(graph, 5, intDataTensor("xz", dataType = 3, value = 0))
        fieldBytes(graph, 5, floatTensor("ys", 0.2f))
        fieldBytes(graph, 5, intDataTensor("yz", dataType = 2, value = 42))
        fieldBytes(
            graph,
            1,
            node(
                "QLinearConv",
                listOf("x", "xs", "xz", "w", "ws", "wz", "ys", "yz"),
                listOf("y"),
            ),
        )
        val params = readModel(graph, inputName = "x", outputName = "y")
        assertEquals(0.05f, params.input!!.scale, 0f)
        assertEquals(0, params.input!!.zeroPoint)
        assertEquals(0.2f, params.output!!.scale, 0f)
        assertEquals(42, params.output!!.zeroPoint)
    }

    @Test
    fun returns_null_when_no_quant_params() {
        val graph = ByteArrayOutputStream()
        fieldBytes(graph, 5, floatTensor("unrelated", 1f))
        fieldBytes(graph, 1, node("Cast", listOf("x"), listOf("y")))
        val params = readModel(graph, inputName = "x", outputName = "y")
        assertNull(params.input)
        assertNull(params.output)
    }

    // ------------------------------------------------------------ 构造器

    private fun readModel(graph: ByteArrayOutputStream, inputName: String, outputName: String): OnnxIoQuantParams {
        val model = ByteArrayOutputStream()
        fieldVarint(model, 1, 8) // ir_version
        fieldBytes(model, 7, graph.toByteArray()) // graph
        val f = File(tmp.root, "quant.onnx")
        f.writeBytes(model.toByteArray())
        return OnnxQuantParamReader.read(f, inputName, outputName)
    }

    private fun node(opType: String, inputs: List<String>, outputs: List<String>): ByteArray {
        val out = ByteArrayOutputStream()
        inputs.forEach { fieldBytes(out, 1, it.toByteArray()) }
        outputs.forEach { fieldBytes(out, 2, it.toByteArray()) }
        fieldBytes(out, 4, opType.toByteArray())
        return out.toByteArray()
    }

    private fun tensorAnnotation(name: String, values: Map<String, String>): ByteArray {
        val out = ByteArrayOutputStream()
        fieldBytes(out, 1, name.toByteArray())
        values.forEach { (k, v) ->
            val entry = ByteArrayOutputStream()
            fieldBytes(entry, 1, k.toByteArray())
            fieldBytes(entry, 2, v.toByteArray())
            fieldBytes(out, 2, entry.toByteArray())
        }
        return out.toByteArray()
    }

    private fun floatTensor(name: String, value: Float): ByteArray {
        val out = ByteArrayOutputStream()
        fieldVarint(out, 2, 1) // FLOAT
        fieldBytes(out, 8, name.toByteArray())
        fieldBytes(out, 4, floatBytes(value)) // float_data（非 packed 单值同样可解析）
        return out.toByteArray()
    }

    private fun floatTensorRaw(name: String, value: Float): ByteArray = rawTensor(name, dataType = 1, raw = floatBytes(value))

    private fun rawTensor(name: String, dataType: Int, raw: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        fieldVarint(out, 2, dataType.toLong())
        fieldBytes(out, 8, name.toByteArray())
        fieldBytes(out, 9, raw)
        return out.toByteArray()
    }

    private fun intDataTensor(name: String, dataType: Int, value: Int): ByteArray {
        val out = ByteArrayOutputStream()
        fieldVarint(out, 2, dataType.toLong())
        fieldBytes(out, 8, name.toByteArray())
        fieldVarint(out, 5, value.toLong()) // int32_data
        return out.toByteArray()
    }

    private fun floatBytes(value: Float): ByteArray =
        ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(value).array()

    private fun varint(out: ByteArrayOutputStream, value: Long) {
        var v = value
        while (true) {
            if ((v and 0x7FL.inv()) == 0L) {
                out.write(v.toInt())
                return
            }
            out.write(((v and 0x7F) or 0x80).toInt())
            v = v ushr 7
        }
    }

    private fun fieldVarint(out: ByteArrayOutputStream, field: Int, value: Long) {
        varint(out, ((field shl 3) or 0).toLong())
        varint(out, value)
    }

    private fun fieldBytes(out: ByteArrayOutputStream, field: Int, payload: ByteArray) {
        varint(out, ((field shl 3) or 2).toLong())
        varint(out, payload.size.toLong())
        out.write(payload)
    }
}
