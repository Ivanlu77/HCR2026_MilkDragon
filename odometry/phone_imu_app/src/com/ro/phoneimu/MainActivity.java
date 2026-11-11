package com.ro.phoneimu;

import android.app.Activity;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * Streams the phone's heading over UDP (JSON, 50 Hz) for the robot base.
 *
 * Yaw angles are the direction of the phone's TOP edge in the ENU world frame,
 * radians CCW from east: yaw_rv uses the magnetometer (absolute north),
 * yaw_grv is gyro+accel only (smooth, arbitrary zero). The PC fuses the two.
 */
public class MainActivity extends Activity implements SensorEventListener {
    private static final int SEND_HZ = 50;
    private static final String DEFAULT_TARGET = "255.255.255.255:5005";

    private SensorManager sm;
    private final Object lock = new Object();
    private final float[] rMat = new float[9];
    private double yawRv = Double.NaN, yawGrv = Double.NaN, tiltDeg = Double.NaN, tGrv = Double.NaN;
    private double rvAcc = -1, gz;
    private final float[] mag = new float[3];
    private int magAcc = -1;

    private volatile String target = DEFAULT_TARGET;
    private volatile boolean running;
    private volatile long sent;
    private volatile String netError = "";
    private Thread sender;

    private WifiManager.WifiLock wifiLock;
    private CompassView compass;
    private TextView linkView, errorView;
    private TextView[] fieldTile, accTile, tiltTile, gyroTile;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private long lastSent, lastUiTime;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        sm = (SensorManager) getSystemService(SENSOR_SERVICE);
        SharedPreferences prefs = getPreferences(MODE_PRIVATE);
        target = prefs.getString("target", DEFAULT_TARGET);

        getWindow().setStatusBarColor(CompassView.BG);
        getWindow().setNavigationBarColor(CompassView.BG);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(CompassView.BG);
        root.setPadding(dp(20), dp(16), dp(20), dp(16));

        // header: title + live link status
        LinearLayout header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = label("Phone IMU", 22, CompassView.TEXT, true);
        header.addView(title, new LinearLayout.LayoutParams(0, -2, 1));
        linkView = label("", 13, CompassView.MUTED, false);
        linkView.setPadding(dp(12), dp(6), dp(12), dp(6));
        header.addView(linkView);
        root.addView(header);
        TextView sub = label("Compass heading of the phone's top edge", 13, CompassView.MUTED, false);
        sub.setPadding(0, dp(2), 0, dp(8));
        root.addView(sub);

        compass = new CompassView(this);
        root.addView(compass, new LinearLayout.LayoutParams(-1, -2));

        // 2x2 status tiles
        LinearLayout row1 = new LinearLayout(this), row2 = new LinearLayout(this);
        fieldTile = tile(row1, "MAGNETIC FIELD");
        accTile = tile(row1, "ACCURACY");
        tiltTile = tile(row2, "TILT");
        gyroTile = tile(row2, "GYRO (REFERENCE)");
        root.addView(row1);
        root.addView(row2);

        // target address
        TextView tl = label("SEND TO  (IP:port, 255.255.255.255 = broadcast)", 11, CompassView.MUTED, true);
        tl.setPadding(dp(4), dp(18), 0, dp(6));
        root.addView(tl);
        LinearLayout row = new LinearLayout(this);
        row.setGravity(Gravity.CENTER_VERTICAL);
        final EditText targetEdit = new EditText(this);
        targetEdit.setText(target);
        targetEdit.setSingleLine(true);
        targetEdit.setTextColor(CompassView.TEXT);
        targetEdit.setTextSize(16);
        targetEdit.setTypeface(Typeface.MONOSPACE);
        targetEdit.setBackground(rounded(0xFF161B22, 0xFF30363D));
        targetEdit.setPadding(dp(14), dp(10), dp(14), dp(10));
        row.addView(targetEdit, new LinearLayout.LayoutParams(0, -2, 1));
        TextView apply = label("Apply", 15, 0xFF0D1117, true);
        apply.setGravity(Gravity.CENTER);
        apply.setBackground(rounded(CompassView.ACCENT, CompassView.ACCENT));
        apply.setPadding(dp(20), dp(10), dp(20), dp(10));
        apply.setOnClickListener(v -> {
            target = targetEdit.getText().toString().trim();
            prefs.edit().putString("target", target).apply();
            apply.setText("Saved");
            ui.postDelayed(() -> apply.setText("Apply"), 1200);
        });
        LinearLayout.LayoutParams ap = new LinearLayout.LayoutParams(-2, -2);
        ap.leftMargin = dp(10);
        row.addView(apply, ap);
        root.addView(row);

        errorView = label("", 12, 0xFFF85149, false);
        errorView.setPadding(dp(4), dp(8), 0, 0);
        root.addView(errorView);

        ScrollView scroll = new ScrollView(this);
        scroll.setFitsSystemWindows(true);   // insets go on the scroller so root keeps its own padding
        scroll.setBackgroundColor(CompassView.BG);
        scroll.addView(root);
        setContentView(scroll);
    }

    private int dp(float v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private TextView label(String s, float sp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        if (bold) t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }

    private GradientDrawable rounded(int fillColor, int strokeColor) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fillColor);
        g.setCornerRadius(dp(14));
        g.setStroke(dp(1), strokeColor);
        return g;
    }

    /** Adds a card with a small caption; returns {value, detail} text views. */
    private TextView[] tile(LinearLayout row, String caption) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(rounded(0xFF161B22, 0xFF21262D));
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        card.addView(label(caption, 11, CompassView.MUTED, true));
        TextView value = label("--", 22, CompassView.TEXT, false);
        value.setTypeface(Typeface.create("sans-serif-light", Typeface.NORMAL));
        card.addView(value);
        TextView detail = label("", 12, CompassView.MUTED, false);
        card.addView(detail);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, -2, 1);
        lp.setMargins(dp(4), dp(4), dp(4), dp(4));
        row.addView(card, lp);
        return new TextView[]{value, detail};
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Wi-Fi power save batches packets for 100-250 ms; a low-latency lock keeps the radio awake.
        WifiManager wm = (WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE);
        int mode = Build.VERSION.SDK_INT >= 29 ? WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                : WifiManager.WIFI_MODE_FULL_HIGH_PERF;
        wifiLock = wm.createWifiLock(mode, "phoneimu");
        wifiLock.acquire();
        for (int type : new int[]{Sensor.TYPE_ROTATION_VECTOR, Sensor.TYPE_GAME_ROTATION_VECTOR,
                Sensor.TYPE_MAGNETIC_FIELD, Sensor.TYPE_GYROSCOPE}) {
            Sensor s = sm.getDefaultSensor(type);
            if (s != null) sm.registerListener(this, s, SensorManager.SENSOR_DELAY_FASTEST);
        }
        running = true;
        sender = new Thread(this::sendLoop, "udp-sender");
        sender.start();
        ui.post(this::refreshUi);
    }

    @Override
    protected void onPause() {
        super.onPause();
        sm.unregisterListener(this);
        if (wifiLock != null && wifiLock.isHeld()) wifiLock.release();
        running = false;
        if (sender != null) sender.interrupt();
        ui.removeCallbacksAndMessages(null);
    }

    /** Direction of the device +Y axis (top edge) in ENU, radians CCW from east. */
    private double topYaw(float[] values) {
        SensorManager.getRotationMatrixFromVector(rMat, values);
        return Math.atan2(rMat[4], rMat[1]);
    }

    @Override
    public void onSensorChanged(SensorEvent e) {
        synchronized (lock) {
            switch (e.sensor.getType()) {
                case Sensor.TYPE_ROTATION_VECTOR:
                    yawRv = topYaw(e.values);
                    tiltDeg = Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, rMat[8]))));
                    rvAcc = e.values.length > 4 ? e.values[4] : -1;  // estimated heading accuracy, rad
                    break;
                case Sensor.TYPE_GAME_ROTATION_VECTOR:
                    yawGrv = topYaw(e.values);
                    tGrv = e.timestamp / 1e9;  // same clock as elapsedRealtimeNanos
                    break;
                case Sensor.TYPE_MAGNETIC_FIELD:
                    System.arraycopy(e.values, 0, mag, 0, 3);
                    magAcc = e.accuracy;
                    break;
                case Sensor.TYPE_GYROSCOPE:
                    gz = e.values[2];
                    break;
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor s, int accuracy) {
        if (s.getType() == Sensor.TYPE_MAGNETIC_FIELD) synchronized (lock) { magAcc = accuracy; }
    }

    private static String num(double v) {
        return Double.isNaN(v) ? "null" : String.format(Locale.US, "%.5f", v);
    }

    private String packet(long seq) {
        synchronized (lock) {
            return "{\"seq\":" + seq
                    + ",\"t\":" + num(SystemClock.elapsedRealtimeNanos() / 1e9)
                    + ",\"yaw_rv\":" + num(yawRv)
                    + ",\"yaw_grv\":" + num(yawGrv)
                    + ",\"t_grv\":" + num(tGrv)
                    + ",\"rv_acc\":" + num(rvAcc)
                    + ",\"mag\":[" + num(mag[0]) + "," + num(mag[1]) + "," + num(mag[2]) + "]"
                    + ",\"mag_acc\":" + magAcc
                    + ",\"gz\":" + num(gz)
                    + ",\"tilt\":" + num(tiltDeg) + "}";
        }
    }

    private void sendLoop() {
        String resolvedFor = null;
        InetAddress addr = null;
        int port = 0;
        long seq = 0;
        try (DatagramSocket sock = new DatagramSocket()) {
            sock.setBroadcast(true);
            while (running) {
                long t0 = SystemClock.elapsedRealtime();
                try {
                    String tgt = target;
                    if (!tgt.equals(resolvedFor)) {
                        int c = tgt.lastIndexOf(':');
                        addr = InetAddress.getByName(tgt.substring(0, c));
                        port = Integer.parseInt(tgt.substring(c + 1));
                        resolvedFor = tgt;
                    }
                    byte[] data = packet(seq++).getBytes(StandardCharsets.UTF_8);
                    sock.send(new DatagramPacket(data, data.length, addr, port));
                    sent++;
                    netError = "";
                } catch (Exception ex) {
                    netError = ex.getClass().getSimpleName() + ": " + ex.getMessage();
                    resolvedFor = null;
                }
                long wait = 1000 / SEND_HZ - (SystemClock.elapsedRealtime() - t0);
                if (wait > 0) SystemClock.sleep(wait);
            }
        } catch (Exception ex) {
            netError = "socket: " + ex.getMessage();
        }
    }

    /** ENU yaw (rad CCW from east) -> compass bearing (deg clockwise from north). */
    private static double bearing(double yawEnu) {
        return Double.isNaN(yawEnu) ? Double.NaN : ((450 - Math.toDegrees(yawEnu)) % 360 + 360) % 360;
    }

    private static String cardinal(double deg) {
        String[] names = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
        return names[(int) Math.round(deg / 45) % 8];
    }

    private static final int GOOD = 0xFF3FB950, WARN = 0xFFD29922, BAD = 0xFFF85149;

    private void refreshUi() {
        long now = SystemClock.elapsedRealtime();
        double rate = lastUiTime == 0 ? 0 : (sent - lastSent) * 1000.0 / (now - lastUiTime);
        lastSent = sent;
        lastUiTime = now;
        synchronized (lock) {
            // Everything shown as compass bearings: degrees clockwise from magnetic north of the phone's top.
            double brg = bearing(yawRv);
            double field = Math.sqrt(mag[0] * mag[0] + mag[1] * mag[1] + mag[2] * mag[2]);
            boolean disturbed = field < 25 || field > 65;
            compass.set(brg, Double.isNaN(brg) ? "" : cardinal(brg), disturbed);

            fieldTile[0].setText(String.format(Locale.US, "%.1f µT", field));
            fieldTile[0].setTextColor(disturbed ? WARN : CompassView.TEXT);
            fieldTile[1].setText(disturbed ? "Disturbed - move away from metal" : "Normal (25-65 µT)");
            fieldTile[1].setTextColor(disturbed ? WARN : GOOD);

            double accDeg = rvAcc < 0 ? Double.NaN : Math.toDegrees(rvAcc);
            boolean uncal = !(accDeg < 90);     // Android reports ~180 deg when it has no heading estimate
            accTile[0].setText(Double.isNaN(accDeg) ? "--"
                    : uncal ? "Low" : String.format(Locale.US, "±%.1f°", accDeg));
            accTile[0].setTextColor(uncal ? WARN : CompassView.TEXT);
            String[] accName = {"unreliable", "low", "medium", "high"};
            boolean magOk = magAcc >= 2 && !uncal;
            accTile[1].setText(magOk ? "Magnetometer " + accName[magAcc]
                    : "Calibrate: wave the phone in a figure 8");
            accTile[1].setTextColor(magOk ? GOOD : WARN);

            tiltTile[0].setText(String.format(Locale.US, "%.1f°", tiltDeg));
            boolean flat = !(tiltDeg > 25);
            tiltTile[1].setText(flat ? "Lying flat" : "Too tilted for a compass");
            tiltTile[1].setTextColor(flat ? GOOD : WARN);

            double g = bearing(yawGrv);
            gyroTile[0].setText(Double.isNaN(g) ? "--" : String.format(Locale.US, "%.1f°", g));
            gyroTile[1].setText(String.format(Locale.US, "Turn rate %+.1f°/s", Math.toDegrees(gz)));
        }
        boolean linkOk = netError.isEmpty() && rate > 5;
        linkView.setText(String.format(Locale.US, "●  %s  %.0f Hz", linkOk ? "Streaming" : "No link", rate));
        linkView.setTextColor(linkOk ? GOOD : BAD);
        linkView.setBackground(rounded(0xFF161B22, linkOk ? 0xFF238636 : 0xFF8E1519));
        errorView.setText(netError);
        ui.postDelayed(this::refreshUi, 100);
    }
}
