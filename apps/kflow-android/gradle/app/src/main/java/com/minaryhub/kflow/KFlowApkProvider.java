package com.minaryhub.kflow;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;

/**
 * Minimal, zero-dependency read-only ContentProvider that exposes SHA-256 verified
 * update APKs inside KFlow's Documents/KFlow-Updates directory to Android's system
 * PackageInstaller via content://com.minaryhub.kflow.apkprovider/<filename>.apk.
 */
public class KFlowApkProvider extends ContentProvider {
    public static final String AUTHORITY = "com.minaryhub.kflow.apkprovider";
    public static final String APK_MIME = "application/vnd.android.package-archive";

    public static File getUpdatesDir(Context context) {
        File base = context.getExternalFilesDir(null);
        if (base == null) {
            base = context.getFilesDir();
        }
        return new File(new File(base, "Documents"), "KFlow-Updates");
    }

    public static Uri uriForApkName(String fileName) {
        return new Uri.Builder()
                .scheme("content")
                .authority(AUTHORITY)
                .appendPath(fileName)
                .build();
    }

    private File resolveVerifiedApk(Uri uri) throws FileNotFoundException {
        Context ctx = getContext();
        if (ctx == null || uri == null) {
            throw new FileNotFoundException("Missing context or URI");
        }
        String seg = uri.getLastPathSegment();
        if (seg == null || seg.isEmpty() || !seg.endsWith(".apk")
                || seg.contains("/") || seg.contains("\\") || seg.contains("..")) {
            throw new FileNotFoundException("Invalid APK name");
        }
        File dir = getUpdatesDir(ctx);
        File target = new File(dir, seg);
        try {
            String dirCanon = dir.getCanonicalPath();
            String fileCanon = target.getCanonicalPath();
            if (!fileCanon.startsWith(dirCanon + File.separator)) {
                throw new FileNotFoundException("Path escapes KFlow-Updates directory");
            }
        } catch (IOException e) {
            throw new FileNotFoundException("Canonical path verification failed");
        }
        if (!target.isFile()) {
            throw new FileNotFoundException("APK not found: " + seg);
        }
        return target;
    }

    @Override
    public boolean onCreate() {
        return true;
    }

    @Override
    public String getType(Uri uri) {
        return APK_MIME;
    }

    @Override
    public Cursor query(Uri uri, String[] projection, String selection, String[] selectionArgs, String sortOrder) {
        File file;
        try {
            file = resolveVerifiedApk(uri);
        } catch (FileNotFoundException e) {
            return null;
        }
        String[] cols = (projection != null && projection.length > 0)
                ? projection
                : new String[] { OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE };
        MatrixCursor cursor = new MatrixCursor(cols, 1);
        Object[] row = new Object[cols.length];
        for (int i = 0; i < cols.length; i++) {
            if (OpenableColumns.DISPLAY_NAME.equals(cols[i])) {
                row[i] = file.getName();
            } else if (OpenableColumns.SIZE.equals(cols[i])) {
                row[i] = file.length();
            }
        }
        cursor.addRow(row);
        return cursor;
    }

    @Override
    public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        if (mode == null || !mode.equals("r")) {
            throw new SecurityException("KFlowApkProvider is read-only");
        }
        File file = resolveVerifiedApk(uri);
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override
    public Uri insert(Uri uri, ContentValues values) {
        throw new UnsupportedOperationException("Read-only provider");
    }

    @Override
    public int delete(Uri uri, String selection, String[] selectionArgs) {
        throw new UnsupportedOperationException("Read-only provider");
    }

    @Override
    public int update(Uri uri, ContentValues values, String selection, String[] selectionArgs) {
        throw new UnsupportedOperationException("Read-only provider");
    }
}
