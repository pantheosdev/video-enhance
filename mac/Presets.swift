import SwiftUI

// Keep this separate from PendingExport. A preset must never select a movie,
// change the destination or transfer the start time of someone else's clip.
struct PictureSettings: Codable, Equatable {
    let size, fps, cleanup, shadows, audio, model: String
    let faces, stabilize, evidence: Bool
    let advanced: AdvancedOptions

    init(_ studio:Studio) {
        size = studio.size
        fps = studio.fps
        cleanup = studio.cleanup
        shadows = studio.shadows
        audio = studio.audio
        model = studio.model
        faces = studio.faces
        stabilize = studio.stabilize
        evidence = studio.evidence
        advanced = studio.advanced
    }

    var supported:Bool {
        let a = advanced
        return ["720","1080","1440","2160"].contains(size)
            && ["auto","keep","24","25","30","50","60"].contains(fps)
            && ["auto","light","full","off"].contains(cleanup)
            && ["auto","gentle","strong","off"].contains(shadows)
            && ["auto","keep","mute"].contains(audio)
            && ["auto","real","fast","video","anime","rebuild","lanczos"].contains(model)
            && [a.aiDetail,a.fidelity,a.sharpening].allSatisfy { (0...100).contains($0) }
            && (0...10).contains(a.filmGrain) && [2,4,10,20].contains(a.partSeconds)
            && [14,17,20].contains(a.crf)
    }

    var description:String {
        var items = [size+"p"]
        if evidence { items.append(advanced.hevc10 == true ? "Evidence · HEVC 10-bit" : "Evidence mode") }
        else {
            items.append(fps == "keep" ? "Original fps" : fps == "auto" ? "Auto fps" : fps+" fps")
            if cleanup != "off" { items.append(cleanup.capitalized+" cleanup") }
            if faces { items.append("Face repair") }
            if stabilize { items.append("Stabilization") }
        }
        if audio == "mute" { items.append("Muted") }
        if !evidence && advanced.combine == true { items.append("Combine frames") }
        if !evidence && advanced.faster == true { items.append("Faster") }
        if advanced.customized { items.append("Advanced") }
        return items.joined(separator:" · ")
    }
}

struct VideoPreset: Identifiable, Codable, Equatable {
    let id: UUID
    let name: String
    let settings: PictureSettings
}

extension Studio {
    var presetURL:URL? {
        historyURL?.deletingPathExtension().appendingPathExtension("presets.json")
    }

    func loadPresets() {
        guard let url = presetURL else { return }
        do {
            let saved = try JSONDecoder().decode([VideoPreset].self,from:Data(contentsOf:url))
            guard Set(saved.map(\.id)).count == saved.count else { throw CocoaError(.fileReadCorruptFile) }
            presets = saved
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            presets = []
        } catch {
            presetsReadOnly = true
            presetError = "Could not read saved presets. The file has been left untouched."
        }
    }

    func applyPreset(_ preset:VideoPreset) {
        guard !running, preset.settings.supported else { return }
        let p = preset.settings
        size = p.size
        fps = p.fps
        cleanup = p.cleanup
        shadows = p.shadows
        audio = p.audio
        model = p.model
        faces = p.faces
        stabilize = p.stabilize
        evidence = p.evidence
        advanced = p.advanced
        estimate = ""
        disk = ""
        status = "Applied “" + preset.name + "”"
    }

    func nameProblem(_ text:String) -> String? {
        let name = text.trimmingCharacters(in:.whitespacesAndNewlines)
        if name.isEmpty { return "Enter a name." }
        if name.count > 60 { return "Use 60 characters or fewer." }
        if presets.contains(where:{ $0.name.localizedCaseInsensitiveCompare(name) == .orderedSame }) {
            return "A preset already has that name."
        }
        return nil
    }

    @discardableResult
    private func writePresets(_ updated:[VideoPreset]) -> Bool {
        guard !running, !presetsReadOnly, let url = presetURL else { return false }
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),
                withIntermediateDirectories:true, attributes:[.posixPermissions:0o700])
            try JSONEncoder().encode(updated).write(to:url,options:.atomic)
            presets = updated
            presetError = ""
            return true
        } catch {
            presetError = "Could not save preset changes. Check available storage and permissions."
            return false
        }
    }

    func savePreset() {
        let settings = PictureSettings(self)
        guard nameProblem(presetName) == nil, settings.supported else { return }
        let preset = VideoPreset(id:UUID(),name:presetName.trimmingCharacters(in:.whitespacesAndNewlines),
                                 settings:settings)
        if writePresets(presets + [preset]) { presetName = "" }
    }

    func removePreset(_ preset:VideoPreset) {
        writePresets(presets.filter { $0.id != preset.id })
    }
}

struct PresetMenu: View {
    @ObservedObject var studio:Studio
    var body:some View {
        Menu {
            ForEach(studio.presets) { preset in
                Button {
                    studio.applyPreset(preset)
                } label: {
                    if preset.settings == PictureSettings(studio) {
                        Label(preset.name,systemImage:"checkmark")
                    } else { Text(preset.name) }
                }.disabled(!preset.settings.supported)
            }
            if !studio.presets.isEmpty { Divider() }
            Button(studio.presets.isEmpty ? "Save Current Settings…" : "Save or Manage Presets…") {
                studio.presetName = ""
                studio.showPresets = true
            }
        } label: { Label("Presets",systemImage:"slider.horizontal.3") }
            .fixedSize().disabled(studio.running)
            .tip("Save and reuse your favourite settings.")
    }
}

struct PresetSheet: View {
    @ObservedObject var studio:Studio
    var body:some View {
        VStack(alignment:.leading,spacing:14) {
            Text("Presets").font(.title2.bold())
            Text("Save picture and audio settings for other videos. Your files, export mode and preview timing stay as they are.")
                .foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
            Text(PictureSettings(studio).description).font(.callout.bold()).fixedSize(horizontal:false,vertical:true)
            HStack {
                TextField("Preset name",text:$studio.presetName).textFieldStyle(.roundedBorder)
                    .onSubmit { studio.savePreset() }
                Button("Save Current Settings",action:studio.savePreset)
                    .tip("Keep the picture settings you chose under this name.")
                    .disabled(studio.presetsReadOnly || studio.nameProblem(studio.presetName) != nil)
            }
            if !studio.presetName.isEmpty, let message = studio.nameProblem(studio.presetName) {
                Text(message).foregroundStyle(.secondary)
            }
            if !studio.presetError.isEmpty { Text(studio.presetError).foregroundStyle(.orange) }
            if !studio.presets.isEmpty {
                Divider()
                ScrollView {
                    VStack(spacing:14) {
                        ForEach(studio.presets) { preset in
                            HStack {
                                VStack(alignment:.leading,spacing:3) {
                                    Text(preset.name).font(.headline).lineLimit(1).truncationMode(.middle)
                                    Text(preset.settings.supported ? preset.settings.description : "Unsupported settings")
                                        .foregroundStyle(.secondary).font(.caption)
                                        .fixedSize(horizontal:false,vertical:true)
                                }
                                Spacer()
                                Button("Apply") {
                                    studio.applyPreset(preset)
                                    studio.showPresets = false
                                }.tip("Use these settings for the open video.").disabled(!preset.settings.supported)
                                Button(role:.destructive) { studio.removingPreset = preset } label: {
                                    Image(systemName:"trash")
                                }.accessibilityLabel("Remove "+preset.name).tip("Delete this preset. Your videos are kept.")
                            }
                        }
                    }.padding(3)
                }.frame(height:164)
            }
            HStack {
                Spacer()
                Button("Done") { studio.showPresets = false }.keyboardShortcut(.cancelAction).tip("Close this window.")
            }
        }.padding(22).frame(width:520)
        .alert(item:$studio.removingPreset) { preset in
            Alert(title:Text("Remove “"+preset.name+"”?"),message:Text("Your videos and unfinished exports will be kept."),
                  primaryButton:.destructive(Text("Remove")) { studio.removePreset(preset) },
                  secondaryButton:.cancel())
        }
    }
}
