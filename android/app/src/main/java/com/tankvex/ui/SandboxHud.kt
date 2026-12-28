package com.tankvex.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.tankvex.render.BrushTool
import com.tankvex.render.HudTelemetry

private val HudBg = Color(0xCC181C18)
private val HudBgGhost = Color(0x77181C18)
private val HudBorder = Color(0xFF4A5448)
private val HudActive = Color(0xFFE6A832)
private val HudAiActive = Color(0xFF6AD48A)
private val BlueTeamColor = Color(0xFF5EA8FA)
private val RedTeamColor = Color(0xFFF06A5A)

@Composable
fun SandboxHud(
    telemetry: HudTelemetry,
    paused: Boolean,
    speed: Float,
    activeBrush: BrushTool,
    brushRadiusMm: Int,
    nPerTeam: Int,
    mapSizeMm: Int,
    onnxReady: Boolean,
    useOnnxAi: Boolean,
    onTogglePause: () -> Unit,
    onSelectSpeed: (Float) -> Unit,
    onSelectBrush: (BrushTool) -> Unit,
    onBrushRadiusChange: (Int) -> Unit,
    onResetProcedural: () -> Unit,
    onSelectTeamSize: (Int) -> Unit,
    onSelectMapSize: (Int) -> Unit,
    onToggleAiMode: () -> Unit,
) {
    var hudVisible by remember { mutableStateOf(true) }
    var setupExpanded by remember { mutableStateOf(false) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .systemBarsPadding()
            .padding(horizontal = 8.dp, vertical = 6.dp),
    ) {
        // Top-Left Compact Battle Status Bar (fits cleanly in narrow portrait width)
        AnimatedVisibility(
            visible = hudVisible,
            enter = fadeIn() + slideInVertically(initialOffsetY = { -it }),
            exit = fadeOut() + slideOutVertically(targetOffsetY = { -it }),
            modifier = Modifier.align(Alignment.TopStart),
        ) {
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .background(HudBg)
                    .border(1.5.dp, HudBorder, RoundedCornerShape(8.dp))
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "B ${telemetry.blueAlive}",
                    color = BlueTeamColor,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
                Text(
                    text = "vs",
                    color = Color(0xFF9EA89C),
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
                Text(
                    text = "R ${telemetry.redAlive}",
                    color = RedTeamColor,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
                val mins = telemetry.matchSeconds / 60
                val secs = telemetry.matchSeconds % 60
                Text(
                    text = "%02d:%02d".format(mins, secs),
                    color = Color(0xFFECEFE8),
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
                Text(
                    text = "${telemetry.fps}fps",
                    color = Color(0xFF9BE07A),
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
                val aiLabel = if (useOnnxAi && onnxReady) "AI:NN" else "AI:BOT"
                Text(
                    text = aiLabel,
                    color = if (useOnnxAi && onnxReady) HudAiActive else Color(0xFFE6C87A),
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    softWrap = false,
                )
            }
        }

        // Top-Right Always-Accessible Hide/Show HUD Toggle Button
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .clip(RoundedCornerShape(8.dp))
                .background(if (hudVisible) HudBg else HudBgGhost)
                .border(1.2.dp, HudBorder, RoundedCornerShape(8.dp))
                .clickable { hudVisible = !hudVisible }
                .padding(horizontal = 9.dp, vertical = 7.dp),
            contentAlignment = Alignment.Center,
        ) {
            PixelEyeIcon(visible = hudVisible)
        }

        // Bottom WorldBox-Style Portrait Sandbox Dock + Collapsible Popovers
        AnimatedVisibility(
            visible = hudVisible,
            enter = fadeIn() + slideInVertically(initialOffsetY = { it }),
            exit = fadeOut() + slideOutVertically(targetOffsetY = { it }),
            modifier = Modifier.align(Alignment.BottomCenter),
        ) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                // Collapsible Battle Setup Popover (Teams 10v10..50v50 & Map 1.5km..3.5km)
                if (setupExpanded) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(HudBg)
                            .border(1.2.dp, HudBorder, RoundedCornerShape(10.dp))
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                        ) {
                            Text(
                                text = "ARMY",
                                color = Color(0xFFB4BEB0),
                                fontSize = 10.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                softWrap = false,
                            )
                            val teamPresets = listOf(10, 20, 30, 50)
                            for (n in teamPresets) {
                                CompactTextChip(
                                    text = "${n}v${n}",
                                    selected = nPerTeam == n,
                                    onClick = { onSelectTeamSize(n) },
                                )
                            }
                        }

                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                        ) {
                            Text(
                                text = "MAP ",
                                color = Color(0xFFB4BEB0),
                                fontSize = 10.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                softWrap = false,
                            )
                            val mapPresets = listOf(
                                1_500_000 to "1.5km",
                                2_500_000 to "2.5km",
                                3_500_000 to "3.5km",
                            )
                            for ((mm, label) in mapPresets) {
                                CompactTextChip(
                                    text = label,
                                    selected = mapSizeMm == mm,
                                    onClick = { onSelectMapSize(mm) },
                                )
                            }
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                }

                // Collapsible Brush Radius Popover when painting terrain
                if (activeBrush != BrushTool.PAN) {
                    Row(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(HudBg)
                            .border(1.dp, HudBorder, RoundedCornerShape(8.dp))
                            .padding(horizontal = 10.dp, vertical = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "SIZE ${brushRadiusMm / 1000}m",
                            color = Color(0xFFE6E8E0),
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            maxLines = 1,
                            softWrap = false,
                        )
                        Spacer(Modifier.width(8.dp))
                        Slider(
                            value = brushRadiusMm.toFloat(),
                            onValueChange = { onBrushRadiusChange(it.toInt()) },
                            valueRange = 15_000f..100_000f,
                            modifier = Modifier.width(150.dp).height(28.dp),
                            colors = SliderDefaults.colors(
                                thumbColor = HudActive,
                                activeTrackColor = HudActive,
                            ),
                        )
                    }
                    Spacer(Modifier.height(6.dp))
                }

                // Main Horizontally Scrollable WorldBox-Style Portrait Dock
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(HudBg)
                        .border(1.5.dp, HudBorder, RoundedCornerShape(10.dp))
                        .horizontalScroll(rememberScrollState())
                        .padding(horizontal = 8.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    // Play / Pause
                    IconToolbarChip(
                        label = if (paused) "PLAY" else "PAUSE",
                        selected = !paused,
                        onClick = onTogglePause,
                    ) {
                        PixelPlayPauseIcon(paused = paused)
                    }

                    // Speed selector (single-line chips, zero duplicate text)
                    val speeds = listOf(0.5f, 1.0f, 2.0f, 5.0f)
                    for (sp in speeds) {
                        val lbl = if (sp == 0.5f) "0.5x" else "${sp.toInt()}x"
                        CompactTextChip(
                            text = lbl,
                            selected = speed == sp,
                            onClick = { onSelectSpeed(sp) },
                        )
                    }

                    DockDivider()

                    // Terrain Brushes
                    for (tool in BrushTool.entries) {
                        IconToolbarChip(
                            label = tool.label,
                            selected = activeBrush == tool,
                            onClick = { onSelectBrush(tool) },
                        ) {
                            PixelBrushIcon(tool = tool)
                        }
                    }

                    DockDivider()

                    // Battle Setup Popover Toggle (shows current Army & Map preset)
                    val mapKmLabel = when {
                        mapSizeMm >= 3_500_000 -> "3.5k"
                        mapSizeMm >= 2_500_000 -> "2.5k"
                        else -> "1.5k"
                    }
                    CompactTextChip(
                        text = "${nPerTeam}v${nPerTeam}·$mapKmLabel",
                        selected = setupExpanded,
                        onClick = { setupExpanded = !setupExpanded },
                    )

                    // Real Neural AI Toggle (AI:NN vs AI:BOT)
                    CompactTextChip(
                        text = if (useOnnxAi && onnxReady) "AI:NN" else "AI:BOT",
                        selected = useOnnxAi && onnxReady,
                        activeColor = HudAiActive,
                        onClick = onToggleAiMode,
                    )

                    // Procedural Map Reroll
                    IconToolbarChip(
                        label = "NEW",
                        selected = false,
                        onClick = onResetProcedural,
                    ) {
                        PixelDiceIcon()
                    }
                }
            }
        }
    }
}

@Composable
private fun DockDivider() {
    Box(
        modifier = Modifier
            .width(1.dp)
            .height(26.dp)
            .background(HudBorder),
    )
}

@Composable
private fun CompactTextChip(
    text: String,
    selected: Boolean,
    activeColor: Color = HudActive,
    onClick: () -> Unit,
) {
    val bg = if (selected) activeColor else Color(0xFF282E26)
    val border = if (selected) Color(0xFFFFE8A6) else HudBorder
    Box(
        modifier = Modifier
            .height(38.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(6.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (selected) Color(0xFF141814) else Color(0xFFEAECE6),
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            maxLines = 1,
            softWrap = false,
        )
    }
}

@Composable
private fun IconToolbarChip(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    icon: @Composable () -> Unit,
) {
    val bg = if (selected) HudActive else Color(0xFF282E26)
    val border = if (selected) Color(0xFFFFE08A) else HudBorder
    Column(
        modifier = Modifier
            .widthIn(min = 46.dp)
            .height(38.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(6.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 7.dp, vertical = 3.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Box(modifier = Modifier.size(16.dp), contentAlignment = Alignment.Center) {
            icon()
        }
        Spacer(Modifier.height(1.dp))
        Text(
            text = label,
            color = if (selected) Color(0xFF141814) else Color(0xFFD6DDD2),
            fontSize = 8.5.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            maxLines = 1,
            softWrap = false,
        )
    }
}

@Composable
private fun PixelEyeIcon(visible: Boolean) {
    Canvas(modifier = Modifier.size(18.dp)) {
        val w = size.width
        val h = size.height
        val c = if (visible) Color(0xFFE6ECE2) else HudActive
        // Crisp pixel eye outline
        drawOval(
            color = c,
            topLeft = Offset(w * 0.08f, h * 0.24f),
            size = Size(w * 0.84f, h * 0.52f),
            style = Stroke(width = w * 0.11f),
        )
        // Pupil
        drawRect(
            color = c,
            topLeft = Offset(w * 0.39f, h * 0.39f),
            size = Size(w * 0.22f, h * 0.22f),
        )
        if (!visible) {
            // Diagonal slash when HUD is hidden
            drawLine(
                color = RedTeamColor,
                start = Offset(w * 0.14f, h * 0.86f),
                end = Offset(w * 0.86f, h * 0.14f),
                strokeWidth = w * 0.13f,
            )
        }
    }
}

@Composable
private fun PixelPlayPauseIcon(paused: Boolean) {
    Canvas(modifier = Modifier.size(15.dp)) {
        val w = size.width
        val h = size.height
        val c = if (paused) Color(0xFF9BE07A) else Color(0xFF141814)
        if (paused) {
            val path = Path().apply {
                moveTo(w * 0.25f, h * 0.15f)
                lineTo(w * 0.85f, h * 0.50f)
                lineTo(w * 0.25f, h * 0.85f)
                close()
            }
            drawPath(path, c)
        } else {
            drawRect(c, Offset(w * 0.22f, h * 0.18f), Size(w * 0.20f, h * 0.64f))
            drawRect(c, Offset(w * 0.58f, h * 0.18f), Size(w * 0.20f, h * 0.64f))
        }
    }
}

@Composable
private fun PixelBrushIcon(tool: BrushTool) {
    Canvas(modifier = Modifier.size(15.dp)) {
        val u = size.width / 8f
        when (tool) {
            BrushTool.PAN -> {
                val c = Color(0xFFDCE4D8)
                drawRect(c, Offset(3 * u, 1 * u), Size(2 * u, 6 * u))
                drawRect(c, Offset(1 * u, 3 * u), Size(6 * u, 2 * u))
            }
            BrushTool.FOREST -> {
                drawRect(Color(0xFF5A3B24), Offset(3 * u, 5 * u), Size(2 * u, 3 * u))
                drawRect(Color(0xFF2E6B2C), Offset(1 * u, 2 * u), Size(6 * u, 4 * u))
                drawRect(Color(0xFF5CB84A), Offset(2 * u, 1 * u), Size(4 * u, 2 * u))
            }
            BrushTool.RIDGE -> {
                drawRect(Color(0xFF6B6960), Offset(1 * u, 4 * u), Size(6 * u, 3 * u))
                drawRect(Color(0xFFA8A290), Offset(2 * u, 2 * u), Size(4 * u, 3 * u))
                drawRect(Color(0xFFD8D2BC), Offset(3 * u, 1 * u), Size(2 * u, 2 * u))
            }
            BrushTool.OBSTACLE -> {
                drawRect(Color(0xFF58524C), Offset(1 * u, 2 * u), Size(6 * u, 5 * u))
                drawRect(Color(0xFF9C9286), Offset(1 * u, 2 * u), Size(5 * u, 2 * u))
                drawRect(Color(0xFF3A3532), Offset(3 * u, 4 * u), Size(2 * u, 2 * u))
            }
            BrushTool.COVER -> {
                drawRect(Color(0xFF9A845C), Offset(1 * u, 4 * u), Size(6 * u, 3 * u))
                drawRect(Color(0xFFD2BC8C), Offset(1 * u, 3 * u), Size(3 * u, 2 * u))
                drawRect(Color(0xFFC4AE7E), Offset(4 * u, 3 * u), Size(3 * u, 2 * u))
            }
            BrushTool.ERASER -> {
                drawRect(Color(0xFF70A444), Offset(1 * u, 2 * u), Size(6 * u, 5 * u))
                drawRect(Color(0xFF92C85C), Offset(2 * u, 3 * u), Size(4 * u, 3 * u))
            }
        }
    }
}

@Composable
private fun PixelDiceIcon() {
    Canvas(modifier = Modifier.size(15.dp)) {
        val u = size.width / 8f
        drawRect(Color(0xFFEAECE4), Offset(1 * u, 1 * u), Size(6 * u, 6 * u))
        val dot = Color(0xFF1C201C)
        drawRect(dot, Offset(2 * u, 2 * u), Size(1.3f * u, 1.3f * u))
        drawRect(dot, Offset(4.7f * u, 2 * u), Size(1.3f * u, 1.3f * u))
        drawRect(dot, Offset(3.35f * u, 3.35f * u), Size(1.3f * u, 1.3f * u))
        drawRect(dot, Offset(2 * u, 4.7f * u), Size(1.3f * u, 1.3f * u))
        drawRect(dot, Offset(4.7f * u, 4.7f * u), Size(1.3f * u, 1.3f * u))
    }
}
