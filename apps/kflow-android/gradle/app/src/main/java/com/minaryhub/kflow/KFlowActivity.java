package com.minaryhub.kflow;

import android.app.NativeActivity;

public class KFlowActivity extends NativeActivity {
    static {
        System.loadLibrary("kflow_android");
    }
}
