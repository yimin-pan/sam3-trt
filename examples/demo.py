"""Explore SAM 3 instance, semantic, box and point segmentation in one window."""

import argparse
import sys
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from sam3_trt import MODEL_DIRS

NATIVE = find_spec("_sam3_trt") is not None
if NATIVE:
    from sam3_trt.native import Detector, Tracker
else:
    import torch
    from sam3_trt.pcs import Detector
    from sam3_trt.tracker import Tracker


ROOT = Path(__file__).resolve().parents[1]
PCS = ROOT / MODEL_DIRS["pcs"]
INSTANCES, SEMANTIC, BOXES, POINTS = range(1, 5)
NAMES = {INSTANCES: "Instances", SEMANTIC: "Semantic", BOXES: "Boxes", POINTS: "Points"}
COLORS = np.array([(118, 185, 0), (0, 159, 230), (233, 180, 86),
                   (66, 228, 240), (178, 114, 0), (115, 85, 240)], np.uint8)


def visible_instances(labels):
    return np.count_nonzero(np.unique(labels))


class Models:
    """Keep one plan resident. Both text modes share the detector."""

    def __init__(self, args, rgb):
        self.rgb = rgb
        self.tokenizer = args.tokenizer
        self.paths = {"pcs": args.plan, "box": args.box_plan, "points": args.points_plan}
        self.kind = self.model = None

    def initial_mode(self):
        for key, mode in (("pcs", INSTANCES), ("box", BOXES), ("points", POINTS)):
            if self.paths[key].is_file():
                return mode
        return INSTANCES

    def predict(self, mode, text, objects, size):
        kind = {BOXES: "box", POINTS: "points"}.get(mode, "pcs")
        if kind != self.kind:
            path = self.paths[kind]
            if not path.is_file():
                raise FileNotFoundError(f"Missing plan. Run sam3-export {kind} and sam3-build {kind}")
            if self.model is not None:
                self.model = self.kind = None
                if not NATIVE:
                    torch.cuda.empty_cache()
            if kind == "pcs":
                self.model = Detector(path, self.tokenizer, threshold=0.3)
            else:
                self.model = Tracker(path, kind)
            self.kind = kind

        if mode == INSTANCES:
            return self.model.labels(self.rgb, text)
        if mode == SEMANTIC:
            return self.model.semantic(self.rgb, text)
        if objects:
            return self.model.segment(self.rgb, objects, prompt_size=size)
        return None


class Viewer:
    def __init__(self, image, predict, mode, text):
        h, w = image.shape[:2]
        scale = min(1, 1200 / w, 800 / h)
        self.image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.size = self.image.shape[1::-1]
        self.predict = predict
        self.mode, self.text = mode, text
        self.reset()
        self.infer(mode, text)

    def reset(self):
        self.objects = ()
        self.editing = self.drag = self.box = None
        self.new_object = self.dirty = True
        self.overlay = self.image
        self.error = ""

    def infer(self, mode, text, objects=()):
        # Keep the previous result and prompts if a plan or input is invalid.
        try:
            labels = self.predict(mode, text, objects, self.size)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            self.error = str(error)
            print(self.error, file=sys.stderr)
            return False
        self.reset()
        self.mode, self.text, self.objects = mode, text, objects
        if labels is not None:
            if mode == INSTANCES:
                print(f"Visible instances for {text} = {visible_instances(labels)}")
            labels = cv2.resize(labels, self.size, interpolation=cv2.INTER_NEAREST)
            ink = self.image.copy()
            mask = labels != 0
            ink[mask] = (0, 255, 0) if mode == SEMANTIC else COLORS[(labels[mask] - 1) % len(COLORS)]
            self.overlay = cv2.addWeighted(ink, 0.45, self.image, 0.55, 0)
        return True

    def key(self, key):
        if key < 0:
            return True
        self.dirty = True
        enter = key in (10, 13)
        if self.editing is not None:
            if key == 27:
                self.editing = None
            elif enter and self.editing:
                self.infer(self.mode, self.editing)
                self.editing = None
            elif key in (8, 127):
                self.editing = self.editing[:-1]
            elif 32 <= key <= 126:
                self.editing += chr(key)
        elif key in (27, ord("q"), ord("Q")):
            return False
        elif ord("1") <= key <= ord("4"):
            mode = key - ord("0")
            if mode != self.mode:
                self.infer(mode, self.text)
        elif key in (ord("r"), ord("R")):
            self.reset()
        elif self.mode in (INSTANCES, SEMANTIC):
            if key in (ord("t"), ord("T")):
                self.editing = ""
            elif enter:
                self.infer(self.mode, self.text)
        elif enter and self.mode == BOXES and self.box and self.drag is None:
            self.infer(BOXES, self.text, self.objects + (self.box,))
        elif enter and self.mode == POINTS:
            self.new_object = True
        return True

    def mouse(self, event, x, y, flags, _data=None):
        w, h = self.size
        if self.drag is None and not (0 <= x < w and 0 <= y < h):
            return
        if self.mode == BOXES and event == cv2.EVENT_LBUTTONDOWN:
            self.drag, self.box = (x, y), None
        elif self.drag and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            x1, x2 = sorted((self.drag[0], min(w, max(0, x))))
            y1, y2 = sorted((self.drag[1], min(h, max(0, y))))
            self.box = (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None
            if event == cv2.EVENT_LBUTTONUP:
                self.drag = None
        elif self.mode == POINTS and event == cv2.EVENT_LBUTTONDOWN:
            click = (x, y, 0 if flags & cv2.EVENT_FLAG_SHIFTKEY else 1)
            groups = self.objects + ((),) if self.new_object else self.objects
            groups = groups[:-1] + (groups[-1] + (click,),)
            if self.infer(POINTS, self.text, groups):
                self.new_object = False
        else:
            return
        self.dirty = True

    def render(self):
        w, h = self.size
        frame = cv2.copyMakeBorder(self.overlay, 0, 82, 0, max(0, 600 - w),
                                   cv2.BORDER_CONSTANT, value=(29, 26, 24))
        if self.mode == BOXES:
            for box in self.objects:
                cv2.rectangle(frame, box[:2], box[2:], (90, 235, 130), 2)
            if self.box:
                cv2.rectangle(frame, self.box[:2], self.box[2:], (0, 210, 255), 2)
        elif self.mode == POINTS:
            for i, clicks in enumerate(self.objects):
                for x, y, positive in clicks:
                    cv2.circle(frame, (x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
                    if positive:
                        cv2.circle(frame, (x, y), 4, COLORS[i % len(COLORS)].tolist(), -1, cv2.LINE_AA)
                    else:
                        cv2.line(frame, (x - 4, y), (x + 4, y), (80, 150, 255), 2)

        white, accent = (240, 240, 240), (195, 230, 90)

        def label(s, y, color=white, x=14):
            cv2.putText(frame, s, (x, h + y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        for key, name in NAMES.items():
            label(f"{key}  {name}", 21, accent if key == self.mode else white, 14 + (key - 1) * 125)
        label("Q  Quit", 21, x=516)
        if self.editing is not None:
            line = f"Prompt  {self.editing}_"
            width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
            label(line, 46, accent, min(14, frame.shape[1] - width - 14))
            label("Enter to apply    Esc to cancel", 68)
            return frame
        if self.mode == BOXES:
            label("Drag to draw or replace a box", 46)
            hint = "Enter to add box    R to reset"
        elif self.mode == POINTS:
            action = "Start" if self.new_object else "Refine"
            label(f"{action} object    Click positive    Shift-click negative", 46)
            hint = "Enter for next object    R to reset"
        else:
            label("T to type a prompt    Enter to run    R to clear", 46)
            hint = self.text
        label(self.error or hint, 68, (90, 150, 255) if self.error else accent)
        return frame

    def run(self):
        title = "SAM 3"
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(title, self.mouse)
        try:
            while True:
                if self.dirty:
                    cv2.imshow(title, self.render())
                    self.dirty = False
                if not self.key(cv2.waitKey(25)) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cv2.destroyAllWindows()


def benchmark(models, text):
    h, w = models.rgb.shape[:2]
    box = (w // 4, h // 4, w // 4 + w // 2, h // 4 + h // 2)
    point = (w / 2, h / 2, 1)
    for mode, objects in ((INSTANCES, ()), (SEMANTIC, ()), (BOXES, [box]), (POINTS, [[point]])):
        models.predict(mode, text, objects, (w, h))  # warm up
        times = []
        for _ in range(100):
            start = perf_counter()
            models.predict(mode, text, objects, (w, h))
            times.append((perf_counter() - start) * 1000)
        print(f"{NAMES[mode]} (100 runs, ms)  mean {np.mean(times):.2f}  std {np.std(times, ddof=1):.2f}"
              f"  min {min(times):.2f}  max {max(times):.2f}")


def save_masks(args, models):
    output = args.output or PCS / "mask.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            text = input("Prompt (empty to exit): ").strip() if args.interactive else args.prompt
            if args.interactive and not text:
                break
            labels = models.predict(INSTANCES, text, (), models.rgb.shape[1::-1])
            mask = (labels != 0).astype(np.uint8) * 255
            if not cv2.imwrite(str(output), mask):
                raise OSError(f"Cannot write {output}")
            print(f"{text} — {visible_instances(labels)} matches, saved {output}")
            if not args.interactive:
                break
        except EOFError:
            break
        except ValueError as error:
            if not args.interactive:
                raise
            print(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="cat", help="Initial text prompt")
    parser.add_argument("--image", type=Path, default=ROOT / "assets/example.png")
    parser.add_argument("--plan", type=Path, default=PCS / "trt/model.plan")
    parser.add_argument("--tokenizer", type=Path, default=PCS / "onnx/tokenizer.json")
    parser.add_argument("--box-plan", type=Path, default=ROOT / MODEL_DIRS["box"] / "trt/model.plan")
    parser.add_argument("--points-plan", type=Path, default=ROOT / MODEL_DIRS["points"] / "trt/model.plan")
    parser.add_argument("--benchmark", action="store_true", help="Time all four modes without a window")
    parser.add_argument("--output", type=Path, help="Save the text foreground mask without a window")
    parser.add_argument("--interactive", action="store_true", help="Enter text prompts in the terminal and save masks")
    args = parser.parse_args()
    if args.benchmark and (args.output or args.interactive):
        parser.error("--benchmark cannot be combined with mask saving")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read {args.image}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    models = Models(args, rgb)
    try:
        if args.output or args.interactive:
            save_masks(args, models)
        elif args.benchmark:
            benchmark(models, args.prompt)
        else:
            Viewer(image, models.predict, models.initial_mode(), args.prompt).run()
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
