package com.reserendipity.fern

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.sp
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.reserendipity.fern.ui.ChatScreen
import com.reserendipity.fern.ui.ChatViewModel
import com.reserendipity.fern.ui.DeviceScreen
import com.reserendipity.fern.ui.FernViewModelFactory
import com.reserendipity.fern.ui.HomeScreen
import com.reserendipity.fern.ui.LibraryScreen
import com.reserendipity.fern.ui.LibraryViewModel
import com.reserendipity.fern.ui.SpeechScreen
import com.reserendipity.fern.ui.SpeechViewModel
import com.reserendipity.fern.ui.theme.FernTheme

class MainActivity : ComponentActivity() {

    private val vmFactory: FernViewModelFactory by lazy {
        FernViewModelFactory((application as FernApp).container)
    }
    private val libraryVm: LibraryViewModel by viewModels { vmFactory }
    private val chatVm: ChatViewModel by viewModels { vmFactory }
    private val speechVm: SpeechViewModel by viewModels { vmFactory }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            FernTheme {
                FernNavHost(libraryVm, chatVm, speechVm)
            }
        }
    }
}

object FernRoutes {
    const val HOME = "home"
    const val LIBRARY = "library"
    const val SPEECH = "speech"
    const val DEVICE = "device"
    const val CHAT_PATTERN = "chat/{modelId}"
    fun chat(modelId: String) = "chat/$modelId"
}

@Composable
fun FernNavHost(
    libraryVm: LibraryViewModel,
    chatVm: ChatViewModel,
    speechVm: SpeechViewModel,
) {
    val nav = rememberNavController()
    val backStack by nav.currentBackStackEntryAsState()
    val route = backStack?.destination?.route
    val showBottomBar = route == null || !route.startsWith("chat")

    val tabs = listOf(
        Triple(FernRoutes.HOME, "🏠", "首页"),
        Triple(FernRoutes.LIBRARY, "📦", "模型库"),
        Triple(FernRoutes.SPEECH, "🎙️", "语音"),
        Triple(FernRoutes.DEVICE, "📱", "设备"),
    )

    val goTab: (String) -> Unit = { target ->
        if (route != target) {
            nav.navigate(target) {
                popUpTo(FernRoutes.HOME) { saveState = true }
                launchSingleTop = true
                restoreState = true
            }
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            if (showBottomBar) {
                NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
                    tabs.forEach { (r, icon, label) ->
                        NavigationBarItem(
                            selected = route == r,
                            onClick = { goTab(r) },
                            icon = { Text(icon, fontSize = 18.sp) },
                            label = { Text(label, fontSize = 11.sp) },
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
                    onOpenChat = { id -> nav.navigate(FernRoutes.chat(id)) },
                    onGoLibrary = { goTab(FernRoutes.LIBRARY) },
                    onGoSpeech = { goTab(FernRoutes.SPEECH) },
                )
            }
            composable(FernRoutes.LIBRARY) {
                LibraryScreen(
                    vm = libraryVm,
                    onOpenChat = { id -> nav.navigate(FernRoutes.chat(id)) },
                )
            }
            composable(FernRoutes.SPEECH) {
                SpeechScreen(
                    vm = speechVm,
                    onGoLibrary = { goTab(FernRoutes.LIBRARY) },
                )
            }
            composable(FernRoutes.DEVICE) {
                DeviceScreen()
            }
            composable(
                route = FernRoutes.CHAT_PATTERN,
                arguments = listOf(navArgument("modelId") { type = NavType.StringType }),
            ) { entry ->
                val modelId = entry.arguments?.getString("modelId").orEmpty()
                ChatScreen(
                    vm = chatVm,
                    modelId = modelId,
                    onBack = { nav.popBackStack() },
                )
            }
        }
    }
}