"""Export a hand-built, rigged vehicle to the local Earth Online workshop.

Install this module in Blender's user scripts/startup folder. Select the
vehicle or a part of its hierarchy, then File > Export > Earth Online Vehicle.
The active receipt is published after the GLB. Previous exports, the stock
fleet and the private coupe are never overwritten.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty


def preset_menu():
    # The engine exports only combinations that the running game accepts.
    try:
        data = json.loads(Path(__file__).with_name("earth_vehicle_presets.json").read_text())
        return {
            key: [("DEFAULT", "Factory", row["factory"])] + [
                (name, name.replace("-", " ").title(), color) for name, color in row["options"]
            ]
            for key, row in data.items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


# Keep strings alive for the lifetime of Blender's dynamic RNA enum.
PRESETS = preset_menu()
DEFAULT = [("DEFAULT", "Factory", "")]
SHAPE_TEXT = "Earth Online panel shape"


def choices(operator, context):
    return PRESETS.get(operator.role, DEFAULT)


def use_factory(operator, context):
    operator.finish = "DEFAULT"


def environment():
    folder = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "earth-online"
    env = Path(os.environ.get("EO_UI_SETTINGS", folder / "settings.json")).with_name("environment.json")
    return json.loads(env.read_text()) if env.is_file() else {}


def checkout():
    cfg = environment()
    root = os.environ.get("EO_REPO_ROOT") or cfg.get("EO_REPO_ROOT")
    if not root or not (Path(root) / "native" / "eo-agents").is_dir():
        raise ValueError("Set EO_REPO_ROOT to the Earth Online checkout")
    return Path(root).resolve()


def workshop():
    override = os.environ.get("EO_VEHICLE_WORKSHOP_ROOT") or environment().get("EO_VEHICLE_WORKSHOP_ROOT")
    return Path(override) if override else checkout() / "external" / "vehicle-workshop"


def check_vehicle(glb, vehicle_id, strict=False):
    """The material roles, and the shape of the outer panels (None from an older checker)."""
    # The game owns alias resolution, preset compatibility and the rig cook.
    root = checkout()
    native = root / "native"
    checker = native / "target" / "release" / "examples" / ("vehicle_presets.exe" if os.name == "nt" else "vehicle_presets")
    if not checker.is_file():
        raise ValueError("In native/ run cargo build --release -p eo-agents --example vehicle_presets")
    result = subprocess.run(
        [str(checker), "--check", vehicle_id, str(glb.resolve())]
        + (["--panel-quality", "strict"] if strict else []),
        cwd=native, env={**os.environ, "EO_REPO_ROOT": str(root)},
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Vehicle registration failed")
    report = json.loads(result.stdout)
    roles = report["materials"]
    if not roles or "VehiclePaint" not in roles:
        raise ValueError("Engine returned an incomplete vehicle report")
    return roles, report.get("panel_quality")


def shape_lines(shape):
    """The panel shape as text for the artist: a headline, then every finding, worst first."""
    if not shape:
        return ["Panel shape not measured. Rebuild the checker."]
    if "error" in shape:
        return ["Panel shape not measured: " + shape["error"]]
    lines = _group_lines(shape, "skin", "Panel shape", shape["verdict"])
    if any(p["group"] == "other" for p in shape["panels"]):
        lines += _group_lines(shape, "other", "Trim, wood and parts behind others", shape["other_verdict"])
    return lines


def _size(kind, row):
    if kind == "shading ripple":
        return "%.2f deg" % row["slope_deg"]
    size = "%.2f mm" % row["amplitude_mm"]
    return size + ", %.2f deg" % row["slope_deg"] if kind == "surface ripple" else size


def _group_lines(shape, group, title, verdict):
    panels = [p for p in shape["panels"] if p["group"] == group]
    count = {}
    for panel in panels:
        count[panel["verdict"]] = count.get(panel["verdict"], 0) + 1
    order = ("fail", "check by eye", "warn", "too coarse", "not judged", "pass")
    lines = ["%s: %s (%s)" % (title, verdict, ", ".join("%d %s" % (count[k], k) for k in order if k in count))]
    for f in shape["findings"]:
        if f["group"] != group:
            continue
        size = _size(f["kind"], f)
        if f["verdict"] == "check by eye":
            again = f["second_look"]
            size += " (second look %s)" % _size(f["kind"], again) if again else " (no second look)"
        # glTF is Y up. Blender shows the same place as X, -Z, Y.
        x, y, z = f["position_m"]
        lines.append("%s %s: %s [%s] %s at Blender X %.3f, Y %.3f, Z %.3f" % (
            f["verdict"], f["kind"], f["place"], f["panel"], size, x, -z, y))
    for panel in panels:
        if panel["verdict"] == "too coarse" and panel["area_m2"] >= 0.05:
            lines.append("too coarse: %s [%s] cannot show a wave under %.0f mm" % (
                panel["place"], panel["panel"], panel["shortest_wave_mm"]))
    return lines


def inspect_export(data):
    magic, version, size, meta_size, chunk = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, chunk) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected a binary glTF 2.0 file")
    doc = json.loads(data[20:20 + meta_size])
    nodes = {n.get("name"): n for n in doc["nodes"]}
    required = {"Seat_FL", "Door_FL"}
    for key in ("FL", "FR", "RL", "RR"):
        required.update({"Wheel_" + key, "Wheel_" + key + "_Spin"})
    missing = sorted(required - nodes.keys())
    if missing:
        raise ValueError("Missing rig objects " + ", ".join(missing))
    if not {"hingeAxis", "openSign", "openLimitRadians"} <= nodes["Door_FL"].get("extras", {}).keys():
        raise ValueError("Door_FL needs hingeAxis, openSign and openLimitRadians")
    if any("uri" in image for image in doc.get("images", [])):
        raise ValueError("Embed the vehicle textures in the GLB")


def publish(context, vehicle_id, selection, strict=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,72}", vehicle_id):
        raise ValueError("Use letters, digits, underscore or dash for the vehicle ID")
    root = workshop()
    root.mkdir(parents=True, exist_ok=True)
    old = list(context.selected_objects)
    with tempfile.TemporaryDirectory(prefix=".vehicle-", dir=root) as temp:
        glb = Path(temp) / "body.glb"
        try:
            if selection:
                if not old:
                    raise ValueError("Select the vehicle")
                for obj in old:
                    while obj.parent:
                        obj = obj.parent
                    for part in [obj, *obj.children_recursive]:
                        if part.name in context.view_layer.objects:
                            part.select_set(True)
            result = bpy.ops.export_scene.gltf(
                filepath=str(glb), export_format="GLB", use_selection=selection,
                export_yup=True, export_extras=True, export_texcoords=True,
                export_normals=True, export_materials="EXPORT", export_animations=False,
                export_cameras=False, export_lights=False,
            )
            if "FINISHED" not in result:
                raise ValueError("Blender did not finish exporting")
        finally:
            if selection:
                for obj in set(context.selected_objects) - set(old):
                    obj.select_set(False)
        data = glb.read_bytes()
        inspect_export(data)
        roles, shape = check_vehicle(glb, vehicle_id, strict)
        sha = hashlib.sha256(data).hexdigest()
        receipt = {
            "version": 1, "id": vehicle_id, "sha256": sha, "bytes": len(data),
            "source": Path(bpy.data.filepath).name or "Local Blender scene",
            "license": "Private local preview only. No redistribution.",
            "exporter": bpy.app.version_string, "materials": roles,
        }
        dst = root / (sha + ".glb")
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest() != sha:
                raise ValueError("Stored GLB failed verification")
        else:
            glb.replace(dst)
        manifest = Path(temp) / "active.json"
        manifest.write_text(json.dumps(receipt, indent=2) + "\n")
        manifest.replace(root / "active.json")
        if shape:
            (root / (sha + ".panels.json")).write_text(json.dumps(shape, indent=1) + "\n")
        return dst, shape


class EO_OT_vehicle_export(bpy.types.Operator):
    bl_idname = "export_scene.earth_vehicle"
    bl_label = "Earth Online Vehicle"
    bl_description = "Use this rigged vehicle on the next local game launch"
    vehicle_id: StringProperty(name="Vehicle ID", description="Reuse this ID to keep the vehicle finishes on later exports")
    selection: BoolProperty(name="Selected hierarchies only", default=False)
    strict: BoolProperty(
        name="Stop on bad panel shape", default=False,
        description="Do not export when a panel fails or the painted skin is too coarse to tell",
    )

    def invoke(self, context, event):
        stem = Path(bpy.data.filepath).stem or "my-car"
        self.vehicle_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem)[:72]
        return context.window_manager.invoke_props_dialog(self, width=410)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "vehicle_id")
        layout.prop(self, "selection")
        layout.prop(self, "strict")
        layout.label(text="Use the same ID to keep this car’s finishes.")
        layout.label(text="Export in metres with +Z forward in glTF.")
        layout.label(text="The game reads the export on its next launch.")

    def execute(self, context):
        try:
            _, shape = publish(context, self.vehicle_id, self.selection, self.strict)
        except (ValueError, RuntimeError, OSError, KeyError, struct.error) as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        lines = shape_lines(shape)
        text = bpy.data.texts.get(SHAPE_TEXT) or bpy.data.texts.new(SHAPE_TEXT)
        text.clear()
        text.write("\n".join(lines) + "\n")
        if not shape or shape.get("verdict") != "pass":
            self.report({"WARNING"}, "\n".join(lines[:4] + ["Full list in the text “%s”" % SHAPE_TEXT]))
        self.report({"INFO"}, "Ready for local play · " + self.vehicle_id)
        return {"FINISHED"}


# The operator writes standard glTF material names, so the same material can
# be reused through linked Blender data, ordinary GLB export or the workshop.
class EO_OT_vehicle_material(bpy.types.Operator):
    bl_idname = "material.earth_vehicle_role"
    bl_label = "Set Vehicle Material"
    bl_options = {"REGISTER", "UNDO"}
    role: EnumProperty(name="Part", items=[
        ("Vehicle" + name, label, "") for name, label in (
            ("Paint", "Body paint"), ("Glass", "Glass"), ("GlassTint", "Tinted glass"),
            ("Windshield", "Windshield"), ("WindshieldInner", "Inner windshield"),
            ("HeadlampLens", "Headlamp cover"), ("TaillampLens", "Tail lamp cover"),
            ("IndicatorLens", "Indicator cover"), ("ReverseLens", "Reverse cover"),
            ("LampLensFrost", "Frosted cover"),
            ("Headlamp", "Headlamp"), ("Taillamp", "Tail light"), ("BrakeLamp", "Brake light"),
            ("EmergencyBlue", "Blue beacon"), ("EmergencyRed", "Red beacon"), ("SignLED", "LED sign"),
            ("Indicator", "Indicator"), ("DRL", "Running light"), ("Reverse", "Reverse light"),
            ("LampReflector", "Reflector"), ("Mirror", "Mirror"),
            ("Tyre", "Tire"), ("Alloy", "Wheel alloy"), ("RimLip", "Rim lip"),
            ("AlloyDark", "Dark alloy"), ("WheelSteel", "Steel wheel"),
            ("Caliper", "Brake caliper"), ("BrakeDisc", "Brake disc"), ("Grille", "Grille"),
            ("Mesh", "Mesh"), ("Speaker", "Speaker"), ("Vent", "Vent"),
            ("MetalCast", "Cast metal"), ("MetalDark", "Dark metal"), ("Steel", "Steel"),
            ("Underbody", "Underbody"), ("TrimBlack", "Black trim"), ("InteriorTrim", "Interior trim"),
            ("Chrome", "Chrome"), ("Brushed", "Brushed metal"), ("Carbon", "Carbon fibre"),
            ("RubberSeal", "Rubber seal"), ("TrimSatin", "Satin trim"), ("TrimGloss", "Gloss trim"),
            ("Leather", "Leather"), ("SeatPerforated", "Perforated leather"), ("SeatFabric", "Fabric"),
            ("Suede", "Suede"), ("Floor", "Carpet"), ("Headliner", "Headliner"),
            ("SeatInsert", "Seat insert"), ("Belt", "Seat belt"), ("Screen", "Display"),
            ("Wood", "Wood"), ("Brass", "Brass"), ("InstrumentGlass", "Instrument glass"),
            ("Interior", "Dashboard"), ("LiveryWhite", "White decal"), ("LiveryDark", "Dark decal"),
            ("LiveryYellow", "Yellow decal"), ("LiveryBodyWhite", "White body wrap"),
            ("LiveryBodyBlack", "Black body wrap"), ("LiveryBodyYellow", "Yellow body wrap"),
        )
    ], update=use_factory)
    finish: EnumProperty(name="Preset", items=choices)
    preset: StringProperty(name="Preset", description="Optional, for example tan-leather")
    single: BoolProperty(name="Separate this object's material", default=True)

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.active_material is not None

    def invoke(self, context, event):
        name = re.sub(r"\.\d{3,}$", "", context.object.active_material.name)
        role, _, preset = name.partition("@")
        self.preset = ""
        if role in PRESETS:
            self.role = role
            if any(option[0] == preset for option in choices(self, context)):
                self.finish = preset
        return context.window_manager.invoke_props_dialog(self, width=380)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "role")
        if self.role == "VehiclePaint":
            layout.label(text="Use Base Color here or press Y in the game.")
        elif self.role in PRESETS:
            layout.prop(self, "finish")
        else:
            layout.prop(self, "preset")
        layout.prop(self, "single")

    def execute(self, context):
        obj = context.object
        mat = obj.active_material
        preset = self.preset.strip()
        if not preset and self.finish and self.finish != "DEFAULT":
            preset = self.finish
        if preset and self.role in PRESETS and not any(item[0] == preset for item in PRESETS[self.role]):
            self.report({"ERROR"}, "Choose a compatible vehicle preset for this part")
            return {"CANCELLED"}
        if preset and (self.role == "VehiclePaint" or not re.fullmatch(r"[a-z0-9-]+", preset)):
            self.report({"ERROR"}, "Choose body paint in game. Other preset names use lowercase letters, numbers and dashes.")
            return {"CANCELLED"}
        if self.single and (mat.users > 1 or obj.data.users > 1):
            slot = obj.material_slots[obj.active_material_index]
            slot.link = "OBJECT"
            slot.material = mat.copy()
            mat = slot.material
        mat.name = self.role + ("@" + preset if preset else "")
        return {"FINISHED"}


class EO_PT_vehicle_material(bpy.types.Panel):
    bl_label = "Earth Online"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        self.layout.operator(EO_OT_vehicle_material.bl_idname)
        self.layout.operator(EO_OT_vehicle_export.bl_idname)
        self.layout.operator(EO_OT_restore_vehicle.bl_idname)


class EO_OT_restore_vehicle(bpy.types.Operator):
    bl_idname = "export_scene.earth_restore_vehicle"
    bl_label = "Restore Earth Online Coupe"
    bl_description = "Use the previous coupe at next launch. Keep the workshop GLB and all saved colors"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        root = workshop()
        active = root / "active.json"
        if active.exists():
            receipt = json.loads(active.read_text())
            previous = hashlib.sha256(active.read_bytes()).hexdigest()
            if receipt.get("version") != 1:
                self.report({"ERROR"}, "Unknown vehicle receipt")
                return {"CANCELLED"}
            active.replace(root / ("previous-" + previous + ".json"))
        self.report({"INFO"}, "The coupe will load next time")
        return {"FINISHED"}


classes = (EO_OT_vehicle_material, EO_OT_vehicle_export, EO_OT_restore_vehicle, EO_PT_vehicle_material)


def menu(self, context):
    self.layout.operator(EO_OT_vehicle_export.bl_idname, text="Earth Online Vehicle (.glb)")


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_export.append(menu)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
