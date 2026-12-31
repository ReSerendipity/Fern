package com.reserendipity.fern.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val FernColors = lightColorScheme(
    primary = Color(0xFF2E6B4F),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD2EBD9),
    onPrimaryContainer = Color(0xFF0C2B1C),
    secondary = Color(0xFF5B7F60),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFDDEDD7),
    onSecondaryContainer = Color(0xFF15261A),
    tertiary = Color(0xFF3F6B7A),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFD3E8F0),
    onTertiaryContainer = Color(0xFF14303B),
    background = Color(0xFFF6F8F2),
    onBackground = Color(0xFF191C19),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF191C19),
    surfaceVariant = Color(0xFFE2EAE0),
    onSurfaceVariant = Color(0xFF424F45),
    outline = Color(0xFF738279),
    outlineVariant = Color(0xFFC6D0C6),
    error = Color(0xFFB3261E),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFF9DEDC),
    onErrorContainer = Color(0xFF410E0B),
)

@Composable
fun FernTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = FernColors,
        typography = Typography(),
        content = content,
    )
}
