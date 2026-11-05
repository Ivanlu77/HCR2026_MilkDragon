package com.ro.phoneimu;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Typeface;
import android.view.View;

import java.util.Locale;

/** Compass rose that rotates so N points at magnetic north; the fixed top marker is the phone's heading. */
public class CompassView extends View {
    static final int BG = 0xFF0D1117, RING = 0xFF30363D, TICK = 0xFF6E7681, TEXT = 0xFFE6EDF3,
            MUTED = 0xFF8B949E, ACCENT = 0xFF58A6FF, NORTH = 0xFFF85149;

    private final Paint stroke = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path marker = new Path();
    private double bearing = Double.NaN;   // degrees clockwise from north
    private String cardinal = "";
    private boolean disturbed;

    public CompassView(Context c) {
        super(c);
        stroke.setStyle(Paint.Style.STROKE);
        text.setTextAlign(Paint.Align.CENTER);
    }

    public void set(double bearingDeg, String cardinal, boolean disturbed) {
        this.bearing = bearingDeg;
        this.cardinal = cardinal;
        this.disturbed = disturbed;
        invalidate();
    }

    @Override
    protected void onMeasure(int w, int h) {
        int size = MeasureSpec.getSize(w);
        setMeasuredDimension(size, size);
    }

    @Override
    protected void onDraw(Canvas c) {
        float s = Math.min(getWidth(), getHeight()), cx = getWidth() / 2f, cy = getHeight() / 2f;
        float r = s * 0.42f;

        // dial face
        fill.setColor(0xFF161B22);
        c.drawCircle(cx, cy, r, fill);
        stroke.setColor(disturbed ? 0xFFD29922 : RING);
        stroke.setStrokeWidth(s * 0.012f);
        c.drawCircle(cx, cy, r, stroke);

        boolean ok = !Double.isNaN(bearing);
        c.save();
        if (ok) c.rotate((float) -bearing, cx, cy);
        for (int d = 0; d < 360; d += 5) {
            boolean major = d % 30 == 0;
            stroke.setColor(major ? TEXT : TICK);
            stroke.setStrokeWidth(s * (major ? 0.008f : 0.004f));
            float len = r * (major ? 0.10f : 0.05f);
            double a = Math.toRadians(d);
            float sx = (float) Math.sin(a), sy = (float) -Math.cos(a);
            c.drawLine(cx + sx * r * 0.97f, cy + sy * r * 0.97f, cx + sx * (r * 0.97f - len), cy + sy * (r * 0.97f - len), stroke);
            if (major) {
                String label = d == 0 ? "N" : d == 90 ? "E" : d == 180 ? "S" : d == 270 ? "W" : String.valueOf(d);
                boolean card = d % 90 == 0;
                text.setTypeface(card ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
                text.setTextSize(s * (card ? 0.065f : 0.04f));
                text.setColor(d == 0 ? NORTH : card ? TEXT : MUTED);
                float lr = r * 0.74f;
                c.save();
                c.rotate(d, cx, cy);                // keep labels upright relative to the rim
                c.drawText(label, cx, cy - lr + text.getTextSize() * 0.35f, text);
                c.restore();
            }
        }
        c.restore();

        // fixed heading marker at the top
        float mt = cy - r - s * 0.02f;
        marker.reset();
        marker.moveTo(cx, mt + s * 0.075f);
        marker.lineTo(cx - s * 0.035f, mt);
        marker.lineTo(cx + s * 0.035f, mt);
        marker.close();
        fill.setColor(ACCENT);
        c.drawPath(marker, fill);

        // readout
        text.setTypeface(Typeface.create("sans-serif-light", Typeface.NORMAL));
        text.setColor(TEXT);
        text.setTextSize(s * 0.15f);
        c.drawText(ok ? String.format(Locale.US, "%.1f°", bearing) : "--", cx, cy + s * 0.035f, text);
        text.setTypeface(Typeface.DEFAULT_BOLD);
        text.setColor(ACCENT);
        text.setTextSize(s * 0.06f);
        c.drawText(ok ? cardinal : "NO DATA", cx, cy + s * 0.12f, text);
    }
}
