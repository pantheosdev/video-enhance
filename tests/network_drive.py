"""Exports to a network drive: a private WebDAV share served by macOS's own web server on this Mac.
WebDAV is the awkward case. It reports no size, ignores locks, has no hard links and won't touch open files."""
import errno
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

ENGINE = Path(os.environ.get("ENHANCE_ENGINE", Path(__file__).resolve().parent.parent))
if not (ENGINE / "enhance.py").is_file():
    ENGINE = Path(__file__).resolve().parent.parent / "video-enhance"
sys.path.insert(0, str(ENGINE))
import enhance

HTTPD, MODULES = Path("/usr/sbin/httpd"), Path("/usr/libexec/apache2")
PLAIN = ["--model", "lanczos", "--cleanup", "off", "--fps", "keep", "--no-color", "--scale", "2", "--chunk-seconds", "1"]
CONF = """ServerRoot "/usr"
ServerName localhost
Listen 127.0.0.1:{port}
PidFile {conf}/httpd.pid
ErrorLog {conf}/error.log
LoadModule mpm_prefork_module libexec/apache2/mod_mpm_prefork.so
LoadModule authz_core_module libexec/apache2/mod_authz_core.so
LoadModule unixd_module libexec/apache2/mod_unixd.so
LoadModule dav_module libexec/apache2/mod_dav.so
LoadModule dav_fs_module libexec/apache2/mod_dav_fs.so
DavLockDB {conf}/lock
DocumentRoot "{share}"
<Directory "{share}">
  Dav On
  Require all granted
</Directory>
"""


def movie(path, seconds):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=320x180:r=10:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", path], check=True)
    return path


def content(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0", "-f", "hash", "-"])


class SmallChecks(unittest.TestCase):
    def test_unknown_free_space(self):
        usage = namedtuple("usage", "total used free")
        with patch.object(shutil, "disk_usage", return_value=usage(0, 0, 0)):
            self.assertIsNone(enhance.free_space("/"))
            enhance.disk_check("/", 10 ** 12)
        with patch.object(shutil, "disk_usage", return_value=usage(100, 100, 0)):       # really full
            self.assertEqual(enhance.free_space("/"), 0)
            with self.assertRaises(enhance.Stop):
                enhance.disk_check("/", 1)

    def test_failed_save_leaves_no_empty_file(self):
        with tempfile.TemporaryDirectory() as d:
            made, dest = Path(d) / "made", Path(d) / "film.mp4"
            made.write_text("film")
            with patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "no links")):
                with patch.object(os, "replace", side_effect=OSError(errno.EIO, "gone")), self.assertRaises(OSError):
                    enhance.publish(made, dest, False)
                self.assertEqual((made.read_text(), dest.exists()), ("film", False))
                dest.write_text("yours")
                with self.assertRaises(FileExistsError):
                    enhance.publish(made, dest, False)
                self.assertEqual(dest.read_text(), "yours")

    def test_drive_without_working_locks(self):
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / ".owner"
            marker.write_text("x")
            real = enhance.fcntl.flock
            for problem in (None, OSError(errno.ENOTSUP, "no locks")):
                def flock(f, how):
                    if f.name == str(marker):
                        if problem:
                            raise problem
                        return None
                    return real(f, how)
                with self.subTest(problem=problem), patch.object(enhance.fcntl, "flock", flock), marker.open() as a, marker.open() as b:
                    with enhance.lock_job("test" + str(os.getpid()), a):
                        with self.assertRaises(BlockingIOError):
                            enhance.lock_job("test" + str(os.getpid()), b)
                    enhance.lock_job("test" + str(os.getpid()), b).close()


@unittest.skipUnless(sys.platform == "darwin" and HTTPD.exists() and (MODULES / "mod_dav_fs.so").exists(), "Needs macOS's web server")
class Drive(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="ve-net-")).resolve()
        self.drive, self.conf = self.root / "drive", self.root / "conf"
        for d in (self.drive, self.conf, self.root / "share"):
            d.mkdir()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        (self.conf / "httpd.conf").write_text(CONF.format(port=self.port, conf=self.conf, share=self.root / "share"))
        self.addCleanup(self.finish)
        self.connect()
        self.src = movie(self.root / "clip.mp4", 6)
        self.there = self.drive / "clip.mp4"
        shutil.copyfile(self.src, self.there)

    def connect(self):
        subprocess.run([HTTPD, "-f", self.conf / "httpd.conf"], check=True)
        for _ in range(50):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    break
            time.sleep(0.1)
        for _ in range(20):         # busy for a moment after a forced disconnect
            r = subprocess.run(["mount_webdav", f"http://127.0.0.1:{self.port}/", self.drive], capture_output=True, text=True)
            if r.returncode == 0:
                return
            time.sleep(1)
        self.fail(f"Could not connect the test drive: {r.stderr}")

    def disconnect(self):
        pid = self.conf / "httpd.pid"
        if pid.exists():
            os.kill(int(pid.read_text()), signal.SIGTERM)
        for _ in range(50):
            if not pid.exists():
                break
            time.sleep(0.1)
        if self.mounted():
            subprocess.run(["umount", "-f", self.drive], check=True)

    def mounted(self):          # os.path.ismount says no once the server is gone
        return f" on {self.drive} (" in subprocess.check_output(["mount"], text=True)

    def finish(self):
        self.disconnect()
        if not self.mounted():
            shutil.rmtree(self.root, ignore_errors=True)

    def command(self, src, out):
        return [sys.executable, "-u", ENGINE / "enhance.py", *PLAIN, "--out", out, src]

    def export(self, src, out):
        r = subprocess.run(self.command(src, out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return r.returncode, r.stdout

    def interrupted(self, action):
        """Start an export on the drive, wait for its first finished part, then act."""
        out = self.drive / "film.mp4"
        # Shells start background programs with Stop ignored, and children would inherit that
        p = subprocess.Popen(self.command(self.there, out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
        text = ""
        for line in p.stdout:
            text += line
            if "frames (" in line:
                action(p)
                break
        try:
            text += p.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:
            p.kill()
            self.fail("The export kept waiting for the drive")
        self.assertNotEqual(p.returncode, 0)
        return out, text

    def check(self, out):
        code, home = self.export(self.src, self.root / "home.mp4")
        self.assertEqual(code, 0, home)
        self.assertEqual(content(out), content(self.root / "home.mp4"))
        self.assertEqual([f.name for f in self.drive.glob(".enhance-*")], [])

    def test_export_and_second_export(self):
        out = self.drive / "film.mp4"
        code, text = self.export(self.there, out)
        self.assertEqual(code, 0, text)
        self.check(out)
        code, text = self.export(self.there, out)
        self.assertIn("Already exists", text)

    def test_double_run_then_stop_and_resume(self):
        second = []

        # Six short parts are quick, so hold the first run while the second one tries
        def held(p):
            p.send_signal(signal.SIGSTOP)
            second.append(self.export(self.there, self.drive / "film.mp4")[1])
            p.send_signal(signal.SIGINT)
            p.send_signal(signal.SIGCONT)
        out, _ = self.interrupted(held)
        self.assertIn("already running", second[0])
        code, text = self.export(self.there, out)
        self.assertEqual(code, 0, text)
        self.assertIn("Picking up", text)
        self.check(out)

    def test_drive_disappears_and_comes_back(self):
        out, text = self.interrupted(lambda p: self.disconnect())
        self.assertNotIn("Traceback", text)
        self.assertIn("drive for the finished video", text)
        self.connect()
        code, text = self.export(self.there, out)
        self.assertEqual(code, 0, text)
        self.assertIn("Picking up", text)
        self.check(out)

    def test_drive_goes_but_its_folder_stays(self):
        """The first thing to fail can be a missing file; the message must still name the drive."""
        sys.path.insert(0, str(ENGINE))
        import enhance
        before = enhance.drive_of(self.drive)
        missing = FileNotFoundError(2, "No such file or directory", str(self.drive / ".enhance-x.work"))
        self.assertFalse(enhance.drive_lost(missing, self.drive, before))
        self.disconnect()
        self.assertTrue(self.drive.is_dir())
        self.assertTrue(enhance.drive_lost(missing, self.drive, before))


if __name__ == "__main__":
    unittest.main()
