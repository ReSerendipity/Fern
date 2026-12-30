package com.reserendipity.fern.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.reserendipity.fern.AppContainer

class FernViewModelFactory(private val container: AppContainer) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        return when {
            modelClass.isAssignableFrom(LibraryViewModel::class.java) -> LibraryViewModel(container) as T
            modelClass.isAssignableFrom(ChatViewModel::class.java) -> ChatViewModel(container) as T
            modelClass.isAssignableFrom(SpeechViewModel::class.java) -> SpeechViewModel(container) as T
            modelClass.isAssignableFrom(UpscaleViewModel::class.java) -> UpscaleViewModel(container) as T
            modelClass.isAssignableFrom(ImageClassifyViewModel::class.java) -> ImageClassifyViewModel(container) as T
            modelClass.isAssignableFrom(DetectionViewModel::class.java) -> DetectionViewModel(container) as T
            modelClass.isAssignableFrom(SegmentationViewModel::class.java) -> SegmentationViewModel(container) as T
            modelClass.isAssignableFrom(T2iViewModel::class.java) -> T2iViewModel(container) as T
            modelClass.isAssignableFrom(SettingsViewModel::class.java) -> SettingsViewModel(container) as T
            else -> throw IllegalArgumentException("Unknown ViewModel class: ${modelClass.name}")
        }
    }
}