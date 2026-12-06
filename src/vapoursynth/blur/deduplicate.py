import vapoursynth as vs
from vapoursynth import core

import blur.interpolate
import blur.utils as u

cur_joined = None
dupe_last_good_idx = 0
dupe_next_good_idx = 0
duped_frames = 0


def find_next_good_frame(clip, duplicate_index: int, threshold: float, max_frames: int):
    last = len(clip) - 1
    if max_frames:
        last = min(last, duplicate_index + max_frames)

    if duplicate_index >= last:
        return None

    # one stats node against the duplicate, frames after it fetched a few ahead
    diff = core.std.PlaneStats(clip, clip[duplicate_index] * len(clip))
    ahead = min(core.num_threads, 4)

    for index, frame in enumerate(
        diff[duplicate_index + 1 : last + 1].frames(prefetch=ahead, backlog=ahead),
        start=duplicate_index + 1,
    ):
        if frame.props["PlaneStatsDiff"] >= threshold:
            return index

    return None


def create_rife_interp(good_frames, duped_frames, model_path: str, gpu_index: int):
    interp = core.rife.RIFE(
        good_frames,
        fps_num=duped_frames,
        fps_den=1,
        model_path=model_path,
        gpu_id=gpu_index,
    )

    return interp[1 : 1 + duped_frames]  # first frame is a duplicate


def create_svp_interp(
    good_frames,
    duped_frames,
    svp_preset: str,
    svp_algorithm: int,
    svp_blocksize: int,
    svp_masking: int,
    svp_gpu: bool,
):
    [super_string, vectors_string, smooth_string] = (
        blur.interpolate.generate_svp_strings(
            new_fps=duped_frames,
            preset=svp_preset,
            algorithm=svp_algorithm,
            blocksize=svp_blocksize,
            # overlap=2,
            # speed="medium",
            masking=svp_masking,
            gpu=svp_gpu,
        )
    )

    super = core.svp1.Super(good_frames, super_string)
    vectors = core.svp1.Analyse(
        super["clip"], super["data"], good_frames, vectors_string
    )

    interp = core.svp2.SmoothFps(
        good_frames,
        super["clip"],
        super["data"],
        vectors["clip"],
        vectors["data"],
        smooth_string,
        src=good_frames,
        fps=good_frames.fps,
    )

    return interp[1 : 1 + duped_frames]  # first frame is a duplicate


def get_interp(
    clip,
    src,
    duplicate_index: int,
    threshold: float,
    max_frames: int,
    interp_creator,
    **kwargs,
):
    global cur_joined, dupe_last_good_idx, dupe_next_good_idx, duped_frames

    last_good = duplicate_index - 1
    next_good = find_next_good_frame(clip, duplicate_index, threshold, max_frames)

    if not next_good:
        cur_joined = None
        return

    dupe_last_good_idx = last_good
    dupe_next_good_idx = next_good
    duped_frames = next_good - last_good

    # generate fake clip which includes the two good frames. this will be used to interpolate between them.
    # todo: possibly including more frames will result in better results?
    good_frames = clip[last_good] + clip[next_good]

    interp = interp_creator(good_frames, duped_frames, **kwargs)
    interp = core.std.AssumeFPS(interp, fpsnum=1, fpsden=1)

    # combine the good frames with the interpolated ones so that vapoursynth can use them by indexing
    # built once per run, every frame in the run indexes into it
    good_before = core.std.Trim(clip, first=0, last=last_good)
    good_after = core.std.Trim(clip, first=next_good)

    # assigned last so a concurrent reader never sees a half built run
    cur_joined = core.std.AssumeFPS(good_before + interp + good_after, src=src)


def create_frame_handler(video, threshold, max_frames, interp_creator, debug, **kwargs):
    clip1 = core.std.AssumeFPS(video, fpsnum=1, fpsden=1)

    def handle_frames(n, f):
        global cur_joined

        if f.props["PlaneStatsDiff"] >= threshold or n == 0:
            cur_joined = None
            return video

        if cur_joined is None:
            get_interp(clip1, video, n, threshold, max_frames, interp_creator, **kwargs)

        interp = cur_joined
        if interp is None:
            # no good frame ahead, leave it as is
            interp = video

        if debug:
            gap = duped_frames - 1
            return core.text.Text(
                clip=interp,
                text=f"duplicate, {gap} gap, diff: {f.props['PlaneStatsDiff']:.4f}",
                alignment=8,
            )

        return interp

    return handle_frames


def fill_drops_rife(
    _video: vs.VideoNode,
    is_full_color_range: bool,
    model_path: str,
    gpu_index: int,
    threshold: float = 0.1,
    max_frames: int | None = None,
    debug=False,
):
    u.check_model_path(model_path)

    def process(video):
        diffclip = core.std.PlaneStats(video, video[0] + video)
        handler = create_frame_handler(
            video,
            threshold,
            max_frames,
            create_rife_interp,
            debug,
            model_path=model_path,
            gpu_index=gpu_index,
        )
        return core.std.FrameEval(video, handler, prop_src=diffclip)

    return u.with_format(_video, is_full_color_range, vs.RGBS, process)


def fill_drops_multiple(
    _video: vs.VideoNode,
    is_full_color_range: bool,
    threshold: float = 0.1,
    max_frames: int | None = None,
    svp_preset=blur.interpolate.DEFAULT_PRESET,
    svp_algorithm=blur.interpolate.DEFAULT_ALGORITHM,
    svp_blocksize=blur.interpolate.DEFAULT_BLOCKSIZE,
    svp_masking=blur.interpolate.DEFAULT_MASKING,
    svp_gpu=blur.interpolate.DEFAULT_GPU,
    debug=False,
):
    def process(video):
        diffclip = core.std.PlaneStats(video, video[0] + video)
        handler = create_frame_handler(
            video,
            threshold,
            max_frames,
            create_svp_interp,
            debug,
            svp_preset=svp_preset,
            svp_algorithm=svp_algorithm,
            svp_blocksize=svp_blocksize,
            svp_masking=svp_masking,
            svp_gpu=svp_gpu,
        )
        return core.std.FrameEval(video, handler, prop_src=diffclip)

    return u.with_format(_video, is_full_color_range, vs.YUV420P8, process)


def fill_drops_old(clip, threshold=0.1, debug=False):
    if not isinstance(clip, vs.VideoNode):
        raise ValueError("This is not a clip")

    differences = core.std.PlaneStats(clip, clip[0] + clip)

    super = core.mv.Super(clip)
    forward_vectors = core.mv.Analyse(super, isb=False)
    backwards_vectors = core.mv.Analyse(super, isb=True)
    filldrops = core.mv.FlowInter(
        clip, super, mvbw=backwards_vectors, mvfw=forward_vectors, ml=1
    )

    def selectFunc(n, f):
        if f.props["PlaneStatsDiff"] < threshold:
            if debug:
                return core.text.Text(
                    filldrops,
                    f"interpolated, diff: {f.props['PlaneStatsDiff']:.3f}",
                    alignment=8,
                )

            return filldrops
        else:
            return clip

    return core.std.FrameEval(clip, selectFunc, prop_src=differences)


def fill_drops_svp(
    video,
    threshold: float = 0.1,
    svp_preset=blur.interpolate.DEFAULT_PRESET,
    svp_algorithm=blur.interpolate.DEFAULT_ALGORITHM,
    svp_blocksize=blur.interpolate.DEFAULT_BLOCKSIZE,
    svp_masking=blur.interpolate.DEFAULT_MASKING,
    svp_gpu=blur.interpolate.DEFAULT_GPU,
    debug=False,
):
    if not isinstance(video, vs.VideoNode):
        raise ValueError("This is not a video")

    [super_string, vectors_string, smooth_string] = (
        blur.interpolate.generate_svp_strings(
            new_fps=video.fps,
            preset=svp_preset,
            algorithm=svp_algorithm,
            blocksize=svp_blocksize,
            masking=svp_masking,
            gpu=svp_gpu,
        )
    )

    super = core.svp1.Super(video, super_string)
    vectors = core.svp1.Analyse(super["clip"], super["data"], video, vectors_string)
    filldrops = core.svp2.SmoothFps(
        video,
        super["clip"],
        super["data"],
        vectors["clip"],
        vectors["data"],
        smooth_string,
        src=video,
        fps=video.fps,
    )

    def selectFunc(n, f):
        if f.props["PlaneStatsDiff"] >= threshold or n == 0:
            return video

        clip_1fps = core.std.AssumeFPS(video, fpsnum=1, fpsden=1)

        good_frames = clip_1fps[n - 1] + clip_1fps[n + 1]

        [super_string, vectors_string, smooth_string] = (
            blur.interpolate.generate_svp_strings(
                new_fps=3,
                preset=svp_preset,
                algorithm=svp_algorithm,
                blocksize=svp_blocksize,
                # overlap=2,
                # speed="medium",
                masking=svp_masking,
                gpu=svp_gpu,
            )
        )

        super = core.svp1.Super(good_frames, super_string)
        vectors = core.svp1.Analyse(
            super["clip"], super["data"], good_frames, vectors_string
        )

        cur_interp = core.svp2.SmoothFps(
            good_frames,
            super["clip"],
            super["data"],
            vectors["clip"],
            vectors["data"],
            smooth_string,
            src=good_frames,
            fps=good_frames.fps,
        )

        # trim edges (they're just the input frames)
        cur_interp = cur_interp[1:-1]

        # combine the good frames with the interpolated ones so that vapoursynth can use them by indexing
        # (i hate how you have to do this, there might be nicer way idk)
        good_before = core.std.Trim(clip_1fps, first=0, last=n - 1)
        good_after = core.std.Trim(clip_1fps, first=n + 1)

        joined = good_before + cur_interp + good_after

        out_video = core.std.AssumeFPS(joined, src=video)

        if debug:
            return core.text.Text(
                out_video,
                f"interpolated, diff: {f.props['PlaneStatsDiff']:.3f}",
                alignment=8,
            )

        return out_video

    differences = core.std.PlaneStats(video, video[0] + video)
    return core.std.FrameEval(video, selectFunc, prop_src=differences)


def fill_drops_mvtools(clip, threshold=0.1, debug=False):
    if not isinstance(clip, vs.VideoNode):
        raise ValueError("This is not a clip")

    differences = core.std.PlaneStats(clip, clip[0] + clip)

    pel = 4
    rfilter = 4
    sharp = 0
    blksize = 4
    overlap = 2
    search = 5
    searchparam = 3
    dct = 5

    super = core.mv.Super(
        clip, hpad=blksize, vpad=blksize, pel=pel, rfilter=rfilter, sharp=sharp
    )

    analyse_args = dict(
        blksize=blksize,
        overlap=overlap,
        search=search,
        searchparam=searchparam,
        dct=dct,
    )

    bv = core.mv.Analyse(super, isb=True, **analyse_args)
    fv = core.mv.Analyse(super, isb=False, **analyse_args)

    filldrops = core.mv.FlowInter(clip, super, mvbw=bv, mvfw=fv, ml=200)

    def selectFunc(n, f):
        if f.props["PlaneStatsDiff"] < threshold:
            if debug:
                return core.text.Text(
                    filldrops,
                    f"interpolated, diff: {f.props['PlaneStatsDiff']:.3f}",
                    alignment=8,
                )

            return filldrops
        else:
            return clip

    return core.std.FrameEval(clip, selectFunc, prop_src=differences)
