package com.reserendipity.fern

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.annotation.DrawableRes
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.sp
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.ui.ChatScreen
import com.reserendipity.fern.ui.ChatViewModel
import com.reserendipity.fern.ui.DetectionScreen
import com.reserendipity.fern.ui.DetectionViewModel
import com.reserendipity.fern.ui.FernViewModelFactory
import com.reserendipity.fern.ui.HomeScreen
import com.reserendipity.fern.ui.ImageClassifyScreen
import com.reserendipity.fern.ui.ImageClassifyViewModel
import com.reserendipity.fern.ui.LibraryScreen
import com.reserendipity.fern.ui.LibraryViewModel
import com.reserendipity.fern.ui.SegmentationScreen
import com.reserendipity.fern.ui.SegmentationViewModel
import com.reserendipity.fern.ui.SettingsScreen
import com.reserendipity.fern.ui.SettingsViewModel
import com.reserendipity.fern.ui.SpeechScreen
import com.reserendipity.fern.ui.SpeechViewModel
import com.reserendipity.fern.ui.T2iScreen
import com.reserendipity.fern.ui.T2iViewModel
import com.reserendipity.fern.ui.UpscaleScreen
import com.reserendipity.fern.ui.UpscaleViewModel
import com.reserendipity.fern.ui.theme.FernTheme

class MainActivity : ComponentActivity() {

    private val vmFactory: FernViewModelFactory by lazy {
        FernViewModelFactory((application as FernApp).container)
    }
    private val libraryVm: LibraryViewModel by viewModels { vmFactory }
    private val chatVm: ChatViewModel by viewModels { vmFactory }
    private val speechVm: SpeechViewModel by viewModels { vmFactory }
    private val upscaleVm: UpscaleViewModel by viewModels { vmFactory }
    private val classifyVm: ImageClassifyViewModel by viewModels { vmFactory }
    private val detectionVm: DetectionViewModel by viewModels { vmFactory }
    private val segmentationVm: SegmentationViewModel by viewModels { vmFactory }
    private val t2iVm: T2iViewModel by viewModels { vmFactory }
    private val settingsVm: SettingsViewModel by viewModels { vmFactory }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            FernTheme {
                FernNavHost(libraryVm, chatVm, speechVm, upscaleVm, classifyVm, detectionVm, segmentationVm, t2iVm, settingsVm)
            }
        }
    }
}

/**
 * 底部只保留 3 个一级入口（首页 / 模型库 / 设置）；
 * 对话、语音、图像超分、图像分类、目标检测、图像分割与内置文生图是二级页面，
 * 从首页快捷卡片或模型库进入，返回后回到原来的 Tab。
 * 这样后续增加模型类型时不会挤压底部导航空间。
 */
object FernRoutes {
    const val HOME = "home"
    const val LIBRARY = "library"
    const val SETTINGS = "settings"
    const val SPEECH = "speech"
    const val UPSCALE = "upscale"
    const val T2I = "t2i"
    const val CLASSIFY = "classify"
    const val CLASSIFY_ARG = "modelId"
    const val CLASSIFY_ROUTE = "classify?$CLASSIFY_ARG={$CLASSIFY_ARG}"
    const val DETECT = "detect"
    const val DETECT_ARG = "modelId"
    const val DETECT_ROUTE = "detect?$DETECT_ARG={$DETECT_ARG}"
    const val SEGMENT = "segment"
    const val SEGMENT_ARG = "modelId"
    const val SEGMENT_ROUTE = "segment?$SEGMENT_ARG={$SEGMENT_ARG}"
    const val CHAT_ARG = "modelId"
    const val CHAT = "chat/{$CHAT_ARG}"
    fun chat(modelId: String) = "chat/${Uri.encode(modelId)}"
    fun classify(modelId: String?) = if (modelId.isNullOrBlank()) CLASSIFY else "classify?$CLASSIFY_ARG=${Uri.encode(modelId)}"
    fun detect(modelId: String?) = if (modelId.isNullOrBlank()) DETECT else "detect?$DETECT_ARG=${Uri.encode(modelId)}"
    fun segment(modelId: String?) = if (modelId.isNullOrBlank()) SEGMENT else "segment?$SEGMENT_ARG=${Uri.encode(modelId)}"
}

private data class BottomTab(val route: String, @param:DrawableRes val icon: Int, val label: String)

@Composable
fun FernNavHost(
    libraryVm: LibraryViewModel,
    chatVm: ChatViewModel,
    speechVm: SpeechViewModel,
    upscaleVm: UpscaleViewModel,
    classifyVm: ImageClassifyViewModel,
    detectionVm: DetectionViewModel,
    segmentationVm: SegmentationViewModel,
    t2iVm: T2iViewModel,
    settingsVm: SettingsViewModel,
) {
    val nav = rememberNavController()
    val backStack by nav.currentBackStackEntryAsState()
    val route = backStack?.destination?.route
    val installed by libraryVm.installed.collectAsState()
    val chatModels = installed.filter { it.task == ModelTask.CHAT }

    val tabs = listOf(
        BottomTab(FernRoutes.HOME, R.drawable.ic_tab_home, stringResource(R.string.nav_home)),
        BottomTab(FernRoutes.LIBRARY, R.drawable.ic_tab_library, stringResource(R.string.nav_library)),
        BottomTab(FernRoutes.SETTINGS, R.drawable.ic_tab_settings, stringResource(R.string.nav_settings)),
    )
    val showBottomBar = route == null || route == FernRoutes.HOME || route == FernRoutes.LIBRARY || route == FernRoutes.SETTINGS

    val goTab: (String) -> Unit = { target ->
        if (route != target) {
            nav.navigate(target) {
                popUpTo(FernRoutes.HOME) { saveState = true }
                launchSingleTop = true
                restoreState = true
            }
        }
    }
    val openChat: (String) -> Unit = { id -> nav.navigate(FernRoutes.chat(id)) }
    val openSpeech: () -> Unit = { nav.navigate(FernRoutes.SPEECH) }
    val openUpscale: () -> Unit = { nav.navigate(FernRoutes.UPSCALE) }
    val openT2i: () -> Unit = { nav.navigate(FernRoutes.T2I) }
    val openClassify: (String?) -> Unit = { id -> nav.navigate(FernRoutes.classify(id)) }
    val openDetect: (String?) -> Unit = { id -> nav.navigate(FernRoutes.detect(id)) }
    val openSegment: (String?) -> Unit = { id -> nav.navigate(FernRoutes.segment(id)) }
    val goLibraryFromSecondary: () -> Unit = {
        nav.navigate(FernRoutes.LIBRARY) {
            popUpTo(FernRoutes.HOME) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            if (showBottomBar) {
                NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
                    tabs.forEach { tab ->
                        NavigationBarItem(
                            selected = route == tab.route,
                            onClick = { goTab(tab.route) },
                            icon = { Icon(painterResource(tab.icon), contentDescription = tab.label) },
                            label = { Text(tab.label, fontSize = 11.sp) },
                        )
                    }
                }
            }
        },
    ) { padding ->
        NavHost(
            navController = nav,
            startDestination = FernRoutes.HOME,
            modifier = Modifier.fillMaxSize().padding(padding),
        ) {
            composable(FernRoutes.HOME) {
                HomeScreen(
                    libraryVm = libraryVm,
                    onStartChat = { id ->
                        if (id != null) openChat(id) else goTab(FernRoutes.LIBRARY)
                    },
                    onOpenChat = openChat,
                    onGoLibrary = { goTab(FernRoutes.LIBRARY) },
                    onGoSpeech = openSpeech,
                    onGoUpscale = openUpscale,
                    onGoClassify = openClassify,
                    onGoDetect = openDetect,
                    onGoSegment = openSegment,
                    onGoT2i = openT2i,
                )
            }
            composable(FernRoutes.LIBRARY) {
                LibraryScreen(
                    vm = libraryVm,
                    onOpenChat = openChat,
                    onOpenUpscale = openUpscale,
                    onOpenClassify = openClassify,
                    onOpenDetect = openDetect,
                    onOpenSegment = openSegment,
                    onOpenT2i = openT2i,
                )
            }
            composable(FernRoutes.SETTINGS) {
                SettingsScreen(vm = settingsVm)
            }
            composable(FernRoutes.SPEECH) {
                SpeechScreen(
                    vm = speechVm,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(FernRoutes.UPSCALE) {
                UpscaleScreen(
                    vm = upscaleVm,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(FernRoutes.T2I) {
                T2iScreen(
                    vm = t2iVm,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(
                route = FernRoutes.CLASSIFY_ROUTE,
                arguments = listOf(
                    navArgument(FernRoutes.CLASSIFY_ARG) {
                        type = NavType.StringType
                        nullable = true
                        defaultValue = null
                    },
                ),
            ) { entry ->
                val initialModelId = entry.arguments?.getString(FernRoutes.CLASSIFY_ARG)
                ImageClassifyScreen(
                    vm = classifyVm,
                    initialModelId = initialModelId,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(
                route = FernRoutes.DETECT_ROUTE,
                arguments = listOf(
                    navArgument(FernRoutes.DETECT_ARG) {
                        type = NavType.StringType
                        nullable = true
                        defaultValue = null
                    },
                ),
            ) { entry ->
                val initialModelId = entry.arguments?.getString(FernRoutes.DETECT_ARG)
                DetectionScreen(
                    vm = detectionVm,
                    initialModelId = initialModelId,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(
                route = FernRoutes.SEGMENT_ROUTE,
                arguments = listOf(
                    navArgument(FernRoutes.SEGMENT_ARG) {
                        type = NavType.StringType
                        nullable = true
                        defaultValue = null
                    },
                ),
            ) { entry ->
                val initialModelId = entry.arguments?.getString(FernRoutes.SEGMENT_ARG)
                SegmentationScreen(
                    vm = segmentationVm,
                    initialModelId = initialModelId,
                    onBack = { nav.popBackStack() },
                    onGoLibrary = goLibraryFromSecondary,
                )
            }
            composable(
                route = FernRoutes.CHAT,
                arguments = listOf(navArgument(FernRoutes.CHAT_ARG) { type = NavType.StringType }),
            ) { entry ->
                val modelId = entry.arguments?.getString(FernRoutes.CHAT_ARG).orEmpty()
                ChatScreen(
                    vm = chatVm,
                    modelId = modelId,
                    chatModels = chatModels,
                    onBack = { nav.popBackStack() },
                )
            }
        }
    }
}
