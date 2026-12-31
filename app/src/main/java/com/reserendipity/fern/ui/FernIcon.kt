package com.reserendipity.fern.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalContentColor
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * 统一的矢量图标入口。
 * 所有图标都来自 res/drawable 下的 VectorDrawable（与 SVG 相同的路径数据），界面中不再使用 emoji。
 */
@Composable
fun FernIcon(
    @DrawableRes res: Int,
    modifier: Modifier = Modifier,
    tint: Color = Color.Unspecified,
    size: Dp = 24.dp,
    contentDescription: String? = null,
) {
    Icon(
        painter = painterResource(res),
        contentDescription = contentDescription,
        tint = if (tint == Color.Unspecified) LocalContentColor.current else tint,
        modifier = modifier.size(size),
    )
}
