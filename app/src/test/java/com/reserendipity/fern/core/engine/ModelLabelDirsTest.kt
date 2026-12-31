package com.reserendipity.fern.core.engine

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelLabelDirsTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun nestedCatalogModelSearchesModelRootForSharedLabels() {
        val modelRoot = tmp.newFolder("models", "efficientnet")
        val nestedDir = File(modelRoot, "xnnpack").apply { mkdirs() }
        assertEquals(listOf(nestedDir, modelRoot), modelLabelSearchDirs(nestedDir))
    }

    @Test
    fun importedModelDoesNotSearchSharedImportsParent() {
        val imports = tmp.newFolder("models", "imports")
        val group = File(imports, "import-mobilenet.onnx").apply { mkdirs() }
        assertEquals(listOf(group), modelLabelSearchDirs(group))
    }

    @Test
    fun nullDirHasNoLabelSearchDirectories() {
        assertEquals(emptyList<File>(), modelLabelSearchDirs(null))
    }
}
