"""在固定目录生成一份 crash 拓扑证据，供独立复核 CLI 演示。"""

from vibretrain.pipeline import run_pipeline

if __name__ == "__main__":
    res = run_pipeline("crash", "/tmp/vibre_demo_crash")
    print("证据目录:", res.root)
    print("恢复:", res.recovery)
