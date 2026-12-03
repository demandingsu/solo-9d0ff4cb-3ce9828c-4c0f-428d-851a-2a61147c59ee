"""引文定位服务 FastAPI 应用。

角色与流程
==========
馆员：
  POST /api/librarian/revisions        按 90° 倍数旋转原图并设竖切线，生成新版次
                                        （所据版次过时 / 切线无效 -> 409/400 退回，
                                         沿用当前拆页，不产生新版次）
  POST /api/librarian/auto-split       自动拆页并发布：给每刀的预定列与可移动区间，
                                       按“移动列数最少”求解合规切线（避开引文内部、
                                       每页均达最小页宽），生成新版次并返回
读者：
  POST /api/citations                  用打开时的版次 + 页号 + 页内框取固定引文号
  GET  /api/citations/{id}             按现行拆页查号：页号、页图地址、页内框，
                                        跨页分开列，拼合恰好覆盖原框内容
  GET  /api/citations/{id}/image       （便捷）直接取该号现行第一页的页图
页图：
  GET  /api/revisions/{rid}/pages/{p}/image   版次固定的永久页图地址
"""
from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from . import geometry, imaging, splitter
from .database import Database
from .sample_image import SAMPLE_WIDTH, ensure_sample_image

DATA_DIR = os.environ.get("DATA_DIR", "/data")
DB_PATH = os.environ.get("DB_PATH", os.path.join(DATA_DIR, "citations.db"))
# 首次建库时的默认拆页（整图中缝一刀，两页），方便打开就能试
DEFAULT_FIRST_CUTS = [SAMPLE_WIDTH // 2]

# 版次发布与取号共用一把进程内锁（配 SQLite 单写者）：自动拆页求解时
# 读取“已登记引文”快照 -> 校验所据版次 -> 追加新版次，三步原子化。
# 因此发布途中到达的取号请求，要么落在快照里（按避让约束计入），
# 要么在新版次生效后才落库（查号按新版次），不会漏掉一刀。
_write_lock = threading.Lock()


class CutWindowIn(BaseModel):
    planned: int = Field(..., description="该刀预定列（旋转后图上的像素列边界）")
    lo: int = Field(..., description="该刀可移动区间下界，含")
    hi: int = Field(..., description="该刀可移动区间上界，含")


class AutoSplitRequest(BaseModel):
    base_revision_id: int = Field(
        ..., description="馆员当前所据版次 id；必须等于现行版次，否则 409 退回"
    )
    rotation: int = Field(..., description="顺时针旋转角，只允许 0/90/180/270（度）")
    min_page_width: int = Field(
        ..., ge=1, description="每页最小宽度（旋转后图上的像素列数，含首尾页）"
    )
    cuts: List[CutWindowIn] = Field(
        ..., description="从左到右每一刀：预定列 + 闭区间可移动范围 [lo, hi]"
    )
    note: str = Field("", description="备注，例如“按版心自动拆页”")


class RevisionCreate(BaseModel):
    base_revision_id: Optional[int] = Field(
        None, description="馆员当前所据版次 id；必须等于现行版次，否则 409 退回"
    )
    rotation: int = Field(..., description="顺时针旋转角，只允许 0/90/180/270（度）")
    cuts: List[int] = Field(
        ..., description="旋转后图上的竖切线（像素列），严格递增且位于图宽之内；空数组=不拆"
    )
    note: str = Field("", description="备注，例如“转正 90° 后按书口重拆”")


class CitationCreate(BaseModel):
    revision_id: int = Field(..., description="读者打开页面时所用的版次 id")
    page_no: int = Field(..., ge=0, description="页号，从 0 开始，自左向右")
    box: List[int] = Field(..., description="页内半开像素框 [x0, y0, x1, y1)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(DATA_DIR, exist_ok=True)
    app.state.source_path = ensure_sample_image(DATA_DIR)
    app.state.db = Database(DB_PATH)
    db: Database = app.state.db
    # 首启播种一个默认版次（沿用整图中缝一刀）
    with _write_lock:
        if db.get_latest_revision() is None:
            db.create_revision(rotation=0, cuts=list(DEFAULT_FIRST_CUTS),
                               note="初始版次：原图中缝默认一刀")
    yield


app = FastAPI(
    title="古籍引文定位服务",
    description=(
        "扫描图转正、重拆之后，读者凭固定引文号仍能定位原处。\n\n"
        "- 馆员按 90° 倍数旋转原图并设竖切线，生成只追加的拆页版次；\n"
        "- 读者用打开时的版次/页号/页内像素框取固定引文号；\n"
        "- 查号按**现行拆页**返回页号、永久页图地址和页内框，"
        "跨页分开列且恰好覆盖原框；\n"
        "- 旧版次页图地址永久有效（版次只追加）。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------- 工具函数

def _base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _source() -> Image.Image:
    return imaging.load_source(app.state.source_path)


def _get_revision_or_404(revision_id: int) -> dict:
    rev = app.state.db.get_revision_by_id(revision_id)
    if rev is None:
        raise HTTPException(status_code=404, detail=f"版次 {revision_id} 不存在")
    return rev


def _png_response(img: Image.Image) -> Response:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return Response(content=buf.getvalue(), media_type="image/png")


def _map_citation_to_current(orig_box: List[int], rev: dict, base_url: str) -> dict:
    """把原图坐标框映射到指定（现行）版次的页内框列表，并校验恰好覆盖。"""
    src = _source()
    width, height = geometry.rotated_size(src.width, src.height, rev["rotation"])
    cur_box = geometry.rotate_box(orig_box, src.width, src.height, rev["rotation"])
    geometry.validate_box(cur_box, width, height)

    regions = geometry.cuts_to_regions(width, rev["cuts"])
    pieces: list[dict] = []
    covered = 0
    for page_no, region in enumerate(regions):
        hit = geometry.intersect_box_with_region(cur_box, region)
        if hit is None:
            continue
        page_box = hit
        covered += geometry.pixel_area(page_box)
        pieces.append({
            "page_no": page_no,
            "page_image_url": f"{base_url}/api/revisions/{rev['id']}/pages/{page_no}/image",
            "page_box": page_box,
        })

    if not pieces:
        raise HTTPException(status_code=500, detail="映射失败：原框在现行版次上没有落到任何页")
    if covered != geometry.pixel_area(cur_box):
        # 数学上不应发生（轴对齐框与页区间必为平铺分割），守住“恰好覆盖”的承诺
        raise HTTPException(
            status_code=500,
            detail=f"覆盖校验失败：覆盖 {covered} 像素，原框 {geometry.pixel_area(cur_box)} 像素",
        )
    return {
        "width": width,
        "height": height,
        "cur_box": cur_box,
        "pieces": pieces,
    }


# ---------------------------------------------------------------- 概览

@app.get("/", tags=["meta"], summary="服务概览与源图信息")
def root(request: Request):
    src = _source()
    latest = app.state.db.get_latest_revision()
    return {
        "service": "古籍引文定位服务",
        "source_image": {
            "url": f"{_base_url(request)}/api/source/image",
            "width": src.width,
            "height": src.height,
        },
        "latest_revision_id": latest["id"] if latest else None,
        "docs": f"{_base_url(request)}/docs",
    }


@app.get("/api/source/image", tags=["meta"], summary="下载内置样例源图 PNG")
def source_image():
    return _png_response(_source())


# ---------------------------------------------------------------- 版次（馆员）

@app.get("/api/revisions", tags=["librarian"], summary="列出全部拆页版次（旧版次永久保留）")
def list_revisions(request: Request):
    src = _source()
    result = []
    for rev in app.state.db.list_revisions():
        width, height = geometry.rotated_size(src.width, src.height, rev["rotation"])
        result.append({
            **rev,
            "rotated_width": width,
            "rotated_height": height,
            "page_count": imaging.page_count(width, rev["cuts"]),
            "rotated_image_url": f"{_base_url(request)}/api/revisions/{rev['id']}/rotated-image",
            "pages_url": f"{_base_url(request)}/api/revisions/{rev['id']}/pages",
        })
    return result


@app.get("/api/revisions/{revision_id}", tags=["librarian"], summary="查看单个版次")
def get_revision(revision_id: int, request: Request):
    rev = _get_revision_or_404(revision_id)
    src = _source()
    width, height = geometry.rotated_size(src.width, src.height, rev["rotation"])
    return {
        **rev,
        "rotated_width": width,
        "rotated_height": height,
        "page_count": imaging.page_count(width, rev["cuts"]),
        "pages": imaging.page_metas(rev["rotation"], rev["cuts"], src.width, src.height),
        "rotated_image_url": f"{_base_url(request)}/api/revisions/{revision_id}/rotated-image",
    }


@app.post(
    "/api/librarian/revisions",
    tags=["librarian"],
    status_code=201,
    summary="馆员：旋转原图并设竖切线，创建新版次",
)
def create_revision(payload: RevisionCreate, request: Request):
    if payload.rotation not in geometry.ROTATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"旋转角只允许 0/90/180/270（90° 的倍数），收到 {payload.rotation}",
        )

    src = _source()
    width, height = geometry.rotated_size(src.width, src.height, payload.rotation)
    try:
        geometry.validate_cuts(payload.cuts, width)
    except ValueError as exc:
        # 切线无效：退回，沿用当前拆页
        raise HTTPException(status_code=400, detail=f"切线无效：{exc}") from exc

    # 锁内复核所据版次并追加，避免与并发发布/取号交错
    with _write_lock:
        latest = app.state.db.get_latest_revision()
        if (
            payload.base_revision_id is not None
            and latest is not None
            and payload.base_revision_id != latest["id"]
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"所据版次 {payload.base_revision_id} 已过时，现行版次为 {latest['id']}；"
                    "请按现行拆页重新设定后再提交（本次退回，未生成新版次）"
                ),
            )
        rev = app.state.db.create_revision(payload.rotation, payload.cuts, payload.note)
    return JSONResponse(
        status_code=201,
        content={
            **rev,
            "rotated_width": width,
            "rotated_height": height,
            "page_count": imaging.page_count(width, rev["cuts"]),
            "pages": imaging.page_metas(rev["rotation"], rev["cuts"], src.width, src.height),
            "rotated_image_url": f"{_base_url(request)}/api/revisions/{rev['id']}/rotated-image",
            "pages_url": f"{_base_url(request)}/api/revisions/{rev['id']}/pages",
        },
    )


@app.get(
    "/api/revisions/{revision_id}/rotated-image",
    tags=["librarian"],
    summary="某版次旋转后的整图（设切线前预览用）",
)
def revision_rotated_image(revision_id: int):
    rev = _get_revision_or_404(revision_id)
    img = imaging.render_rotated(_source(), rev["rotation"])
    return _png_response(img)


@app.post(
    "/api/librarian/auto-split",
    tags=["librarian"],
    status_code=201,
    summary="馆员：自动拆页并发布（避开已登记引文，移动列数最少）",
    description=(
        "接收所据版次、目标转角、最小页宽，以及从左到右每刀的预定列与可移动区间。\n\n"
        "- 每页宽度（首尾页含图边）都必须 ≥ `min_page_width`；\n"
        "- 切线不得穿过任何**已登记引文**的内部，贴左/右边缘允许；\n"
        "- 引文以新版次生效前已登记者为准（发布与取号共用写锁，快照不漏算）；\n"
        "- 在全部合规方案中取 `sum(|cut-planned|)` 最小的一组；\n"
        "- 所据版次过时 / 无解 / 写入失败 -> 409/422/500，不产生新版次。\n\n"
        "返回新版次与最终切线（含每刀移动列数）。"
    ),
)
def auto_split(payload: AutoSplitRequest, request: Request):
    src = _source()
    if payload.rotation not in geometry.ROTATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"旋转角只允许 0/90/180/270（90° 的倍数），收到 {payload.rotation}",
        )
    width, height = geometry.rotated_size(src.width, src.height, payload.rotation)

    # ---- 入参校验（在加锁前做纯校验，尽量缩短临界区）----
    windows = [
        splitter.CutWindow(planned=w.planned, lo=w.lo, hi=w.hi)
        for w in payload.cuts
    ]
    for idx, w in enumerate(windows):
        if w.lo > w.hi:
            raise HTTPException(
                status_code=400,
                detail=f"第 {idx + 1} 刀可移动区间非法：[{w.lo}, {w.hi}] 下界大于上界",
            )
        if not (0 < w.planned < width):
            raise HTTPException(
                status_code=400,
                detail=f"第 {idx + 1} 刀预定列 {w.planned} 不在 (0, {width}) 内",
            )
    if payload.min_page_width > width:
        raise HTTPException(
            status_code=400,
            detail=f"最小页宽 {payload.min_page_width} 大于旋转后图宽 {width}，无解",
        )
    # 预定的顺序须从左到右（可移动区间允许多少重叠，求解器保证严格递增）
    for idx in range(1, len(windows)):
        if windows[idx].planned <= windows[idx - 1].planned:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"第 {idx + 1} 刀预定列 {windows[idx].planned} 不大于第 {idx} 刀 "
                    f"{windows[idx - 1].planned}；预定列须从左到右"
                ),
            )

    # ---- 临界区：引文快照 -> 过时校验 -> 求解 -> 追加版次 ----
    with _write_lock:
        latest = app.state.db.get_latest_revision()
        if latest is not None and payload.base_revision_id != latest["id"]:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"所据版次 {payload.base_revision_id} 已过时，现行版次为 {latest['id']}；"
                    "请按现行拆页重新设定后再提交（本次退回，未生成新版次）"
                ),
            )
        # 以新版次生效前已登记的引文为准：快照取当前最大序号
        snap_seq = app.state.db.next_citation_seq()
        citation_boxes = app.state.db.list_citation_orig_boxes(snap_seq)
        # 防御：快照须包含截至读序号的每一号（发布与取号共用 _write_lock，
        # 正常情况下不可能缺失；若缺失说明锁/存储被外部写穿透，拒绝发布）
        if len(citation_boxes) != snap_seq:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"引文快照不完整（序号到 {snap_seq}，仅取到 {len(citation_boxes)} 条）；"
                    "未生成新版次"
                ),
            )

        # 引文原图框 -> 旋转后图框 -> 禁止落刀的列
        rotated_boxes = [
            geometry.rotate_box(b, src.width, src.height, payload.rotation)
            for b in citation_boxes
        ]
        forbidden = splitter.forbidden_columns(rotated_boxes, width)

        try:
            cuts = splitter.solve_cuts(
                width=width,
                min_page_width=payload.min_page_width,
                windows=windows,
                forbidden=forbidden,
            )
        except splitter.NoFeasibleSplit as exc:
            raise HTTPException(status_code=422, detail=f"无解：{exc}") from exc

        try:
            geometry.validate_cuts(cuts, width)
        except ValueError as exc:  # 防御：求解器产出应恒合法
            raise HTTPException(status_code=500, detail=f"求解结果非法：{exc}") from exc

        try:
            rev = app.state.db.create_revision(
                rotation=payload.rotation,
                cuts=cuts,
                note=payload.note or "自动拆页",
                cut_windows=[w.__dict__ for w in windows],
                min_page_width=payload.min_page_width,
            )
        except Exception as exc:  # 写入失败：不产生新版次
            raise HTTPException(
                status_code=500,
                detail=f"写入失败，未生成新版次：{exc}",
            ) from exc

    regions = geometry.cuts_to_regions(width, cuts)
    pages = imaging.page_metas(payload.rotation, cuts, src.width, src.height)
    moved = [
        {
            "cut_index": i,
            "planned": w.planned,
            "published": c,
            "moved_columns": abs(c - w.planned),
        }
        for i, (w, c) in enumerate(zip(windows, cuts))
    ]
    return JSONResponse(
        status_code=201,
        content={
            **rev,
            "rotated_width": width,
            "rotated_height": height,
            "min_page_width": payload.min_page_width,
            "page_count": len(regions),
            "page_widths": [xe - xs for xs, xe in regions],
            "all_pages_min_width_ok": all(
                xe - xs >= payload.min_page_width for xs, xe in regions
            ),
            "cuts": cuts,
            "cut_moves": moved,
            "total_moved_columns": sum(m["moved_columns"] for m in moved),
            "avoided_citation_count": len(citation_boxes),
            "citation_snapshot_seq": snap_seq,
            "citation_snapshot": (
                "以新版次生效前已登记的引文为准；快照序号 = 发布时已发放的最大引文序号"
            ),
            "pages": pages,
            "rotated_image_url": f"{_base_url(request)}/api/revisions/{rev['id']}/rotated-image",
            "pages_url": f"{_base_url(request)}/api/revisions/{rev['id']}/pages",
        },
    )


@app.get("/api/revisions/{revision_id}/pages", tags=["pages"], summary="列出该版次全部页的元信息")
def list_pages(revision_id: int, request: Request):
    rev = _get_revision_or_404(revision_id)
    src = _source()
    metas = imaging.page_metas(rev["rotation"], rev["cuts"], src.width, src.height)
    for m in metas:
        m["page_image_url"] = (
            f"{_base_url(request)}/api/revisions/{revision_id}/pages/{m['page_no']}/image"
        )
    return {"revision_id": revision_id, "pages": metas}


@app.get(
    "/api/revisions/{revision_id}/pages/{page_no}/image",
    tags=["pages"],
    summary="页图（永久地址：版次只追加，旧地址始终可打开）",
)
def page_image(revision_id: int, page_no: int):
    rev = _get_revision_or_404(revision_id)
    try:
        img, _ = imaging.render_page(_source(), rev["rotation"], rev["cuts"], page_no)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _png_response(img)


# ---------------------------------------------------------------- 引文（读者）

@app.post(
    "/api/citations",
    tags=["reader"],
    status_code=201,
    summary="读者：按打开时的版次/页号/页内框取固定引文号",
)
def create_citation(payload: CitationCreate, request: Request):
    # 取号与版次发布共用写锁：保证“发布途中取号”要么计入发布的引文快照，
    # 要么在新版次生效后登记（查号按新版次），两种情形都不会被切线切穿。
    try:
        with _write_lock:
            rev = _get_revision_or_404(payload.revision_id)
            src = _source()
            width, height = geometry.rotated_size(src.width, src.height, rev["rotation"])
            regions = geometry.cuts_to_regions(width, rev["cuts"])
            if not 0 <= payload.page_no < len(regions):
                raise HTTPException(
                    status_code=400,
                    detail=f"页号 {payload.page_no} 越界：该版次共 {len(regions)} 页",
                )
            page_width = regions[payload.page_no][1] - regions[payload.page_no][0]
            try:
                geometry.validate_box(payload.box, page_width, height)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            # 页内半开框 -> 旋转后整图框 -> 原图框（持久化原图坐标）
            xs = regions[payload.page_no][0]
            lx0, ly0, lx1, ly1 = payload.box
            rotated_box = [xs + lx0, ly0, xs + lx1, ly1]
            orig_box = geometry.unrotate_box(
                rotated_box, src.width, src.height, rev["rotation"]
            )

            citation = app.state.db.create_citation(
                orig_box=orig_box,
                revision_id=rev["id"],
                page_no=payload.page_no,
                page_box=payload.box,
            )
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=500, detail=f"写入失败，未取到号：{exc}") from exc
    return {
        **citation,
        "lookup_url": f"{_base_url(request)}/api/citations/{citation['citation_id']}",
    }


@app.get(
    "/api/citations/{citation_id}",
    tags=["reader"],
    summary="查号：按现行拆页返回页号/页图地址/页内框（跨页分开列）",
)
def lookup_citation(citation_id: str, request: Request):
    # 查号与发布串行化：发布在写锁内“快照引文 -> 求解 -> 追加版次”，
    # 这里读锁内取引文与现行版次并映射，避免读到半套状态导致定位与版次错配。
    with _write_lock:
        citation = app.state.db.get_citation_by_id(citation_id)
        if citation is None:
            raise HTTPException(status_code=404, detail=f"引文号 {citation_id} 不存在")
        latest = app.state.db.get_latest_revision()
        assert latest is not None
        mapping = _map_citation_to_current(
            citation["orig_box"], latest, _base_url(request)
        )

    return {
        "citation_id": citation["citation_id"],
        "orig_box": citation["orig_box"],
        "current_revision_id": latest["id"],
        "current_revision_no": latest["revision_no"],
        "cross_page": len(mapping["pieces"]) > 1,
        "page_count": len(mapping["pieces"]),
        # 现行拆页上的整图框（旋转后坐标系），便于核对
        "current_rotated_box": mapping["cur_box"],
        "locations": mapping["pieces"],
        "taken_at": {
            "revision_id": citation["revision_id"],
            "page_no": citation["page_no"],
            "page_box": citation["page_box"],
        },
    }


@app.get(
    "/api/citations/{citation_id}/image",
    tags=["reader"],
    summary="便捷接口：该号在现行拆页下第一落点的页图",
)
def citation_image(citation_id: str):
    citation = app.state.db.get_citation_by_id(citation_id)
    if citation is None:
        raise HTTPException(status_code=404, detail=f"引文号 {citation_id} 不存在")
    latest = app.state.db.get_latest_revision()
    assert latest is not None
    mapping = _map_citation_to_current(citation["orig_box"], latest, "")
    first = mapping["pieces"][0]
    img, _ = imaging.render_page(
        _source(), latest["rotation"], latest["cuts"], first["page_no"]
    )
    return _png_response(img)


@app.get("/api/citations", tags=["reader"], summary="列出已取的全部引文号")
def list_citations():
    return app.state.db.list_citations()
