"""Package the extension as a single, replaceable commons-layout.vsix."""

from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET
import zipfile


root = Path(__file__).resolve().parent
renderer = root.parents[1] / "Application/build_js/layout_preview"
files = {name: root / name for name in [
    "package.json", "extension.js", "tokens.js", "fields.js", "parameters.json", "preview.js", "README.md", "LICENSE",
    "media/layout-preview.css", "media/layout-preview.js",
]}
files.update({
    f"media/renderer/{name}": renderer / name
    for name in ["layout_preview.js", "layout_preview.wasm", "layout_preview.data"]
})
for name, path in files.items():
    if name != "parameters.json" and not path.is_file():
        raise FileNotFoundError(f"Missing package input {path}. Build layout_preview in Application/build_js before packaging.")

config = (root.parents[1] / "Application/src/tracker/core/default_config.cpp").read_text(encoding="utf-8")
# Skip quoted C++ strings and comments when looking for CONFIG registrations.
registrations = re.compile(r'^[ \t]*CONFIG\s*\(\s*"(\w+)"\s*,|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"', re.M)
parameters = sorted({match[1] for match in registrations.finditer(config) if match[1]})
if not parameters:
    raise ValueError("No TRex parameter registrations found in default_config.cpp")
(root / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
package_text = (root / "package.json").read_text()
package = json.loads(package_text)
major, minor, patch = map(int, package["version"].split("."))
package["version"] = f"{major}.{minor}.{patch + 1}"
package_text = re.sub(r'("version"\s*:\s*")[^"]+(")',
    lambda match: match[1] + package["version"] + match[2], package_text, count=1)
(root / "package.json").write_text(package_text)
output = root / "commons-layout.vsix"
temporary = root / "commons-layout.vsix.tmp"

manifest = ET.Element("PackageManifest", {
    "xmlns": "http://schemas.microsoft.com/developer/vsx-schema/2011", "Version": "2.0.0"
})
metadata = ET.SubElement(manifest, "Metadata")
ET.SubElement(metadata, "Identity", {"Language": "en-US", "Id": package["name"],
    "Version": package["version"], "Publisher": package["publisher"]})
ET.SubElement(metadata, "DisplayName").text = package["displayName"]
ET.SubElement(metadata, "Description", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"}).text = package["description"]
ET.SubElement(metadata, "Tags").text = ",".join(package["keywords"])
ET.SubElement(metadata, "Categories").text = ",".join(package["categories"])
properties = ET.SubElement(metadata, "Properties")
ET.SubElement(properties, "Property", {"Id": "Microsoft.VisualStudio.Code.Engine", "Value": package["engines"]["vscode"]})
ET.SubElement(properties, "Property", {"Id": "Microsoft.VisualStudio.Code.ExtensionKind", "Value": "workspace"})
ET.SubElement(ET.SubElement(manifest, "Installation"), "InstallationTarget", {"Id": "Microsoft.VisualStudio.Code"})
ET.SubElement(manifest, "Dependencies")
assets = ET.SubElement(manifest, "Assets")
for asset_type, name in [("Microsoft.VisualStudio.Code.Manifest", "package.json"),
                         ("Microsoft.VisualStudio.Services.Content.Details", "README.md"),
                         ("Microsoft.VisualStudio.Services.Content.License", "LICENSE")]:
    ET.SubElement(assets, "Asset", {"Type": asset_type, "Path": "extension/" + name, "Addressable": "true"})

content_types = ET.Element("Types", {"xmlns": "http://schemas.openxmlformats.org/package/2006/content-types"})
for extension, content_type in [("json", "application/json"), ("js", "application/javascript"),
                                ("css", "text/css"), ("wasm", "application/wasm"),
                                ("data", "application/octet-stream"), ("md", "text/markdown"), ("vsixmanifest", "text/xml")]:
    ET.SubElement(content_types, "Default", {"Extension": extension, "ContentType": content_type})
ET.SubElement(content_types, "Override", {"PartName": "/extension/LICENSE", "ContentType": "text/plain"})

with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("extension.vsixmanifest", ET.tostring(manifest, encoding="utf-8", xml_declaration=True))
    archive.writestr("[Content_Types].xml", ET.tostring(content_types, encoding="utf-8", xml_declaration=True))
    for name, path in files.items():
        archive.write(path, "extension/" + name)
with zipfile.ZipFile(temporary) as archive:
    assert archive.testzip() is None
    for name, path in files.items():
        assert archive.read("extension/" + name) == path.read_bytes()
temporary.replace(output)

for previous in root.glob("commons-layout-*.vsix"):
    if re.fullmatch(r"commons-layout-\d+\.\d+\.\d+\.vsix", previous.name):
        previous.unlink()
print(f"Packaged and verified {output.name}, internal version {package['version']} ({output.stat().st_size} bytes)")
