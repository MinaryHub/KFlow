package com.minaryhub.kflow;

import android.app.NativeActivity;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.FileObserver;
import android.provider.Settings;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;

public class KFlowActivity extends NativeActivity {
    private static final String INSTALL_REQUEST_FILE = ".install-request";

    static {
        System.loadLibrary("kflow_android");
    }

    private File mUpdatesDir;
    private FileObserver mUpdateObserver;
    private volatile String mPendingApkName;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Window window = getWindow();
        if (window != null) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            window.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS);
            int studioDark = Color.rgb(20, 24, 31);
            window.setStatusBarColor(studioDark);
            window.setNavigationBarColor(studioDark);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                WindowManager.LayoutParams lp = window.getAttributes();
                lp.layoutInDisplayCutoutMode =
                        WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
                window.setAttributes(lp);
            }
            View decor = window.getDecorView();
            if (decor != null) {
                decor.setBackgroundColor(studioDark);
            }
        }

        setupUpdateObserver();
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Resume pending in-app APK installation right after user enables "Install unknown apps"
        String pending = mPendingApkName;
        if (pending != null) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O
                    || getPackageManager().canRequestPackageInstalls()) {
                mPendingApkName = null;
                launchApkInstaller(pending);
            }
        } else {
            checkInstallRequestFile();
        }
    }

    @Override
    protected void onDestroy() {
        if (mUpdateObserver != null) {
            mUpdateObserver.stopWatching();
            mUpdateObserver = null;
        }
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    private void setupUpdateObserver() {
        mUpdatesDir = KFlowApkProvider.getUpdatesDir(this);
        if (!mUpdatesDir.exists()) {
            mUpdatesDir.mkdirs();
        }
        // Clear stale trigger left over from a previous process
        File stale = new File(mUpdatesDir, INSTALL_REQUEST_FILE);
        if (stale.exists()) {
            stale.delete();
        }

        final int mask = FileObserver.CLOSE_WRITE | FileObserver.MOVED_TO;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            mUpdateObserver = new FileObserver(mUpdatesDir, mask) {
                @Override
                public void onEvent(int event, String path) {
                    if (INSTALL_REQUEST_FILE.equals(path)) {
                        runOnUiThread(KFlowActivity.this::checkInstallRequestFile);
                    }
                }
            };
        } else {
            mUpdateObserver = new FileObserver(mUpdatesDir.getAbsolutePath(), mask) {
                @Override
                public void onEvent(int event, String path) {
                    if (INSTALL_REQUEST_FILE.equals(path)) {
                        runOnUiThread(KFlowActivity.this::checkInstallRequestFile);
                    }
                }
            };
        }
        mUpdateObserver.startWatching();
    }

    private void checkInstallRequestFile() {
        if (mUpdatesDir == null) {
            return;
        }
        File req = new File(mUpdatesDir, INSTALL_REQUEST_FILE);
        if (!req.isFile()) {
            return;
        }
        String apkName = null;
        try (BufferedReader br = new BufferedReader(new FileReader(req))) {
            String line = br.readLine();
            if (line != null) {
                apkName = line.trim();
            }
        } catch (IOException ignored) {
            return;
        } finally {
            req.delete();
        }
        if (apkName == null || apkName.isEmpty() || !apkName.endsWith(".apk")
                || apkName.contains("/") || apkName.contains("\\") || apkName.contains("..")) {
            return;
        }
        File apkFile = new File(mUpdatesDir, apkName);
        if (!apkFile.isFile()) {
            return;
        }
        requestOrLaunchApkInstall(apkName);
    }

    private void requestOrLaunchApkInstall(String apkName) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                && !getPackageManager().canRequestPackageInstalls()) {
            mPendingApkName = apkName;
            Intent settingsIntent = new Intent(
                    Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                    Uri.parse("package:" + getPackageName())
            );
            settingsIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            try {
                startActivity(settingsIntent);
            } catch (Exception ignored) {
                // Fall back to direct installer attempt if Settings intent is unavailable
                mPendingApkName = null;
                launchApkInstaller(apkName);
            }
            return;
        }
        launchApkInstaller(apkName);
    }

    private void launchApkInstaller(String apkName) {
        Uri contentUri = KFlowApkProvider.uriForApkName(apkName);
        Intent intent = new Intent(Intent.ACTION_VIEW);
        intent.setDataAndType(contentUri, KFlowApkProvider.APK_MIME);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
        try {
            startActivity(intent);
        } catch (Exception ignored) {
            // Best-effort handoff; user can still tap the verified APK in Files app
        }
    }
}
