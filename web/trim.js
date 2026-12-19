// Local file inspection and compressed packet copying. The source never leaves
// this module when the worker needs a shorter segment.
const LIMIT = 64 * 1024 * 1024;
const fmt = (t) => {
  const tenths = Math.round(t * 10);
  return Math.floor(tenths / 600) + ":" + ((tenths % 600) / 10).toFixed(1).padStart(4, "0");
};
const $ = (id) => document.getElementById(id);

export function clipSelector(changed) {
  const video = $("excerpt"),
    slider = $("clipStart"),
    length = $("clipLength");
  let current,
    preview,
    revision = 0,
    timer;

  function releasePreview() {
    if (!preview) return;
    video.pause();
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(preview);
    preview = null;
  }

  function clear() {
    revision++;
    clearTimeout(timer);
    releasePreview();
    current?.input.dispose();
    current = null;
    $("trimmer").hidden = true;
  }

  async function prepare() {
    if (!current) return;
    const id = ++revision;
    const { file, input, kit, starts, duration } = current;
    const i = Number(slider.value),
      start = starts[i];
    const end = Math.min(duration, start + Number(length.value));
    $("earlier").disabled = i === 0;
    $("later").disabled = i === starts.length - 1;
    $("clipRange").textContent = fmt(start) + " – " + fmt(end);
    slider.setAttribute("aria-valuetext", fmt(start));
    clearTimeout(timer);
    releasePreview();
    changed(null, "Preparing selection on this device…");
    timer = setTimeout(async () => {
      try {
        const target = new kit.BufferTarget();
        const output = new kit.Output({ format: new kit.Mp4OutputFormat(), target });
        const cut = await kit.Conversion.init({
          input,
          output,
          tracks: "primary",
          tags: {},
          trim: { start, end },
          copy: { mode: "forced", boundaryPolicy: "shrink", shiftTolerance: 0.05 },
          showWarnings: false,
        });
        if (id !== revision) return;
        if (!cut.isValid || cut.discardedTracks.some((t) => t.track?.type === "video"))
          throw Error();
        await cut.execute();
        if (id !== revision) return;
        if (!target.buffer?.byteLength) throw Error();
        if (target.buffer.byteLength > LIMIT) {
          changed(null, "This selection exceeds 64 MB. Choose a shorter length.", true);
          return;
        }
        const stem = file.name.replace(/\.[^.]+$/, "");
        const piece = new File(
          [target.buffer],
          stem + " (" + fmt(start).replace(":", "-") + ").mp4",
          { type: "video/mp4" },
        );
        preview = URL.createObjectURL(piece);
        video.src = preview;
        const missingAudio = cut.discardedTracks.some((t) => t.track?.type === "audio");
        changed(
          piece,
          "Ready · " +
            (piece.size / 1048576).toFixed(1) +
            " MB · Only this selection will upload." +
            (missingAudio ? " Audio unavailable." : ""),
        );
      } catch {
        if (id === revision)
          changed(
            null,
            "Couldn’t prepare this section. Try a different start or choose an H.264 MP4.",
            true,
          );
      }
    }, 130);
  }

  slider.oninput = length.onchange = prepare;
  $("earlier").onclick = () => {
    slider.stepDown();
    prepare();
  };
  $("later").onclick = () => {
    slider.stepUp();
    prepare();
  };

  async function select(file) {
    clear();
    const id = revision;
    if (!file?.size) return changed(null, "Choose a video file saved on this device.", true);
    if (
      !/\.(mov|mp4|m4v)$/i.test(file.name) &&
      !["video/mp4", "video/quicktime"].includes(file.type)
    )
      return changed(null, "Choose an MP4 or MOV video.", true);
    changed(null, "Checking video…");
    let input;
    try {
      const kit = await import("/mediabunny.mjs");
      if (id !== revision) return;
      input = new kit.Input({ source: new kit.BlobSource(file), formats: [kit.MP4, kit.QTFF] });
      const track = await input.getPrimaryVideoTrack();
      if (!track) throw Error();
      const [width, height, duration, codec, total] = await Promise.all([
        track.getCodedWidth(),
        track.getCodedHeight(),
        track.computeDuration(),
        track.getCodec(),
        input.computeDuration(),
      ]);
      if (id !== revision) return;
      if (!Number.isFinite(duration) || !duration || duration < 0.3) throw Error();
      if (!["avc", "hevc", "av1"].includes(codec))
        return changed(null, "Unsupported codec. Choose an H.264 or HEVC MP4 or MOV.", true);
      if (
        Math.max(width, height) > 1920 ||
        width * height > 1920 * 1080 ||
        Math.min(width, height) < 120
      )
        return changed(
          null,
          "This video is " + width + " × " + height + ". Choose a version up to 1080p.",
          true,
        );
      if (file.size <= LIMIT && Math.max(duration, total) <= 20.05) {
        return changed(file, "Ready · " + duration.toFixed(1) + " s · " + width + " × " + height);
      }
      // Index timestamps alone. Fetch encoded data only for the selected play.
      const sink = new kit.EncodedPacketSink(track);
      const opts = { metadataOnly: true };
      const starts = [];
      let packet = await sink.getFirstKeyPacket(opts);
      while (packet && duration - packet.timestamp >= 0.4 && starts.length < 10000) {
        if (id !== revision) return;
        starts.push(Math.max(0, packet.timestamp));
        packet = await sink.getNextKeyPacket(packet, opts);
      }
      if (id !== revision) return;
      if (!starts.length) throw Error();
      current = { input, kit, starts, file, duration };
      input = null;
      $("sourceDuration").textContent = fmt(duration) + " total";
      $("trimmer").hidden = false;
      slider.max = starts.length - 1;
      slider.value = 0;
      slider.disabled = starts.length === 1;
      length.value = "12";
      prepare();
    } catch {
      if (id === revision)
        changed(
          null,
          "Couldn’t read this file. Choose a downloaded MP4 or MOV using Browse.",
          true,
        );
    } finally {
      input?.dispose();
    }
  }
  return { select, clear };
}
