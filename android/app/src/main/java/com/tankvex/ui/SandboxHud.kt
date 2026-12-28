package com.tankvex.ui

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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.tankvex.render.BrushTool
import com.tankvex.render.HudTelemetry

private val HudBg = Color(0xCC181C18)
private val HudBorder = Color(0xFF4A5448)
private val HudActive = Color(0xFFE6A832)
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
    onnxReady: Boolean,
    onTogglePause: () -> Unit,
    onSelectSpeed: (Float) -> Unit,
    onSelectBrush: (BrushTool) -> Unit,
    onBrushRadiusChange: (Int) -> Unit,
    onResetProcedural: () -> Unit,
    onToggleTeamSize: () -> Unit,
) {
    Box(modifier = Modifier.fillMaxSize().padding(10.dp)) {
        // Compact Top Battle Counter Bar
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .clip(RoundedCornerShape(8.dp))
                .background(HudBg)
                .border(1.5.dp, HudBorder, RoundedCornerShape(8.dp))
                .padding(horizontal = 14.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Text(
                text = "BLUE ${telemetry.blueAlive}",
                color = BlueTeamColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace,
            )
            Text(
                text = "VS",
                color = Color(0xFFB8C0B4),
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                fontFamily = FontFamily.Monospace,
            )
            Text(
                text = "RED ${telemetry.redAlive}",
                color = RedTeamColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace,
            )
            val mins = telemetry.matchSeconds / 60
            val secs = telemetry.matchSeconds % 60
            Text(
                text = "%02d:%02d".format(mins, secs),
                color = Color(0xFFECEFE8),
                fontSize = 13.sp,
                fontFamily = FontFamily.Monospace,
            )
            Text(
                text = "${telemetry.fps} FPS",
                color = Color(0xFF9BE07A),
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
            )
            Text(
                text = if (onnxReady) "AI:ONNX" else "AI:BOT",
                color = Color(0xFFE6C87A),
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        // Bottom WorldBox-Style Sandbox Toolbar
        Column(
            modifier = Modifier.align(Alignment.BottomCenter),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            if (activeBrush != BrushTool.PAN) {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(HudBg)
                        .border(1.dp, HudBorder, RoundedCornerShape(8.dp))
                        .padding(horizontal = 12.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "BRUSH ${brushRadiusMm / 1000}m",
                        color = Color(0xFFE6E8E0),
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                    Spacer(Modifier.width(8.dp))
                    Slider(
                        value = brushRadiusMm.toFloat(),
                        onValueChange = { onBrushRadiusChange(it.toInt()) },
                        valueRange = 15_000f..80_000f,
                        modifier = Modifier.width(140.dp).height(28.dp),
                        colors = SliderDefaults.colors(
                            thumbColor = HudActive,
                            activeTrackColor = HudActive,
                        ),
                    )
                }
                Spacer(Modifier.height(6.dp))
            }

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
                ToolbarChip(
                    label = if (paused) "PLAY" else "PAUSE",
                    selected = !paused,
                    onClick = onTogglePause,
                ) {
                    PixelPlayPauseIcon(paused = paused)
                }

                // Speed selector (0.5x, 1x, 2x, 5x)
                val speeds = listOf(0.5f, 1.0f, 2.0f, 5.0f)
                for (sp in speeds) {
                    val lbl = if (sp == 0.5f) "0.5x" else "${sp.toInt()}x"
                    ToolbarChip(
                        label = lbl,
                        selected = speed == sp,
                        onClick = { onSelectSpeed(sp) },
                    ) {
                        Text(
                            text = lbl,
                            color = if (speed == sp) Color(0xFF141814) else Color(0xFFEAECE6),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }

                Spacer(Modifier.width(4.dp))

                // Terrain Brushes
                for (tool in BrushTool.entries) {
                    ToolbarChip(
                        label = tool.label,
                        selected = activeBrush == tool,
                        onClick = { onSelectBrush(tool) },
                    ) {
                        PixelBrushIcon(tool = tool)
                    }
                }

                Spacer(Modifier.width(4.dp))

                // Team size toggle (10v10 / 20v20)
                ToolbarChip(
                    label = "${nPerTeam}v${nPerTeam}",
                    selected = nPerTeam == 20,
                    onClick = onToggleTeamSize,
                ) {
                    Text(
                        text = "${nPerTeam}v${nPerTeam}",
                        color = if (nPerTeam == 20) Color(0xFF141814) else Color(0xFFEAECE6),
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                    )
                }

                // Procedural Map Reroll
                ToolbarChip(
                    label = "NEW MAP",
                    selected = false,
                    onClick = onResetProcedural,
                ) {
                    PixelDiceIcon()
                }
            }
        }
    }
}

@Composable
private fun ToolbarChip(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    icon: @Composable () -> Unit,
) {
    val bg = if (selected) HudActive else Color(0xFF282E26)
    val border = if (selected) Color(0xFFFFE08A) else HudBorder
    Column(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(6.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 5.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(modifier = Modifier.size(20.dp), contentAlignment = Alignment.Center) {
            icon()
        }
        Text(
            text = label,
            color = if (selected) Color(0xFF141814) else Color(0xFFD6DDD2),
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
        )
    }
}

@Composable
private fun PixelPlayPauseIcon(paused: Boolean) {
    Canvas(modifier = Modifier.size(16.dp)) {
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
    Canvas(modifier = Modifier.size(16.dp)) {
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
    Canvas(modifier = Modifier.size(16.dp)) {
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
