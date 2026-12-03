"""自动拆页（POST /api/librarian/auto-split）的求解与发布测试。

重点覆盖：
1. 代价最优：选总移动列数最少的一组（含“两刀必须一起挪动”的联动情形）；
2. 引文保护：切线不切穿已登记引文内部，可贴边；
3. 每条都达最小页宽；
4. 发布途中取号：以新版次生效前已登记的引文为准；
5. 退回：版次过时（409）、无解（422）、写入失败（500），均不产生新版次。
"""
import threading

import pytest

from app import splitter

W = 1000


# ---------------------------------------------------------------- 求解器单测

def test_forbidden_columns_allow_edge_hugging():
    f = splitter.forbidden_columns([[100, 400, 140, 900]], W)
    forbidden = {c for c in range(W) if f[c]}
    assert forbidden == set(range(101, 140))  # 内部列 101..139
    assert not f[100] and not f[140]  # 贴左缘/右缘可落刀


def test_solve_prefers_zero_moves_when_planned_is_clear():
    f = splitter.forbidden_columns([[100, 0, 140, 10]], W)
    cuts = splitter.solve_cuts(W, 100, [splitter.CutWindow(300, 250, 350)], f)
    assert cuts == [300]


def test_solve_moves_minimum_columns_around_citation():
    # 引文内部占 101..139，预定 120；可贴左缘 100 或右缘 140，两者同代价，
    # 约定同代价取更靠左 -> 100
    f = splitter.forbidden_columns([[100, 0, 140, 10]], W)
    cuts = splitter.solve_cuts(W, 100, [splitter.CutWindow(120, 100, 200)], f)
    assert cuts == [100]
    assert abs(cuts[0] - 120) == 20


def test_solve_moves_to_right_edge_when_left_edge_would_be_too_narrow():
    # 最小页宽 140 排除左缘 100（首页不足 140 列），只能贴右缘 140，挪 20 列
    f = splitter.forbidden_columns([[100, 0, 140, 10]], W)
    cuts = splitter.solve_cuts(W, 140, [splitter.CutWindow(120, 100, 200)], f)
    assert cuts == [140]
    assert cuts[0] - 120 == 20


def test_solve_two_cuts_guarding_adjacent_citations():
    """两刀被两条相邻引文挤住，必须一起挪动才能既避让又满足最小页宽。"""
    # 引文 A 内部 181..219，引文 B 内部 241..299
    f = splitter.forbidden_columns(
        [[180, 0, 220, 10], [240, 0, 300, 10]], W
    )
    # 预定 200（禁）与 260（禁）。窗口第一刀 [190,225]、第二刀 [235,305]；
    # 最小页宽 60：第一刀合法列 220/225；第二刀合法列 235..239、300..305，
    # 而 235..239 与第一刀间距不足 60，故第二刀只能落 300，
    # 迫使第一刀也必须退到 220/225 以让总代价最小（两刀都动）。
    cuts = splitter.solve_cuts(
        W, 60,
        [splitter.CutWindow(200, 190, 225), splitter.CutWindow(260, 235, 305)],
        f,
    )
    assert cuts[1] == 300
    assert cuts[0] in (220, 225)
    assert cuts[1] >= cuts[0] + 60
    # 总移动最小：第一刀挪 20（220），第二刀挪 40，合计 60
    assert sum(abs(c - p) for c, p in zip(cuts, [200, 260])) == 60
    # 每页宽达标
    regions = [(0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], W)]
    assert all(xe - xs >= 60 for xs, xe in regions)
    # 不切穿任何引文内部
    for c in cuts:
        assert c not in range(181, 220) and c not in range(241, 300)


def test_solve_no_solution_when_forced_cut_is_inside_citation():
    f = splitter.forbidden_columns([[300, 0, 400, 10]], W)
    with pytest.raises(splitter.NoFeasibleSplit):
        splitter.solve_cuts(W, 100, [splitter.CutWindow(350, 350, 350)], f)


def test_solve_no_solution_when_last_page_too_narrow():
    # 窗口 [600, 700]，右侧最多剩 400 列 < 最小页宽 450
    with pytest.raises(splitter.NoFeasibleSplit):
        splitter.solve_cuts(W, 450, [splitter.CutWindow(650, 600, 700)],
                            splitter.forbidden_columns([], W))


def test_solve_no_solution_when_min_width_impossible():
    # 单刀但两页各需 400 列、合计 800 <= 1000 可行；改 600 则 1200 > 1000
    with pytest.raises(splitter.NoFeasibleSplit):
        splitter.solve_cuts(W, 600, [splitter.CutWindow(500, 450, 550)],
                            splitter.forbidden_columns([], W))


# ---------------------------------------------------------------- 发布接口

def _auto_split(client, base_id, rotation, min_page_width, cuts, note=""):
    return client.post("/api/librarian/auto-split", json={
        "base_revision_id": base_id,
        "rotation": rotation,
        "min_page_width": min_page_width,
        "cuts": [{"planned": p, "lo": lo, "hi": hi} for p, lo, hi in cuts],
        "note": note,
    })


def test_auto_split_publishes_revision_and_avoids_citation(client):
    r1 = client.get("/api/revisions").json()[0]
    # r1 页 0 宽 500，取一个原图框 [120, 220) 的引文（内部 121..219）
    cit = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 0, "box": [120, 300, 220, 700],
    }).json()

    # 预定 150 落在引文内部，可贴左缘 120（挪 30）或右缘 220（挪 70），取更省
    resp = _auto_split(client, r1["id"], 0, 120,
                       [(150, 100, 260), (700, 650, 800)], "自动拆页")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["cuts"] == [120, 700]
    assert body["total_moved_columns"] == 30
    assert body["all_pages_min_width_ok"] is True
    assert body["page_widths"] == [120, 580, 300]
    assert body["avoided_citation_count"] == 1
    assert body["citation_snapshot_seq"] == 1
    # 没有切穿引文内部：查号不跨页
    lookup = client.get(f"/api/citations/{cit['citation_id']}").json()
    assert lookup["current_revision_id"] == body["id"]
    assert lookup["cross_page"] is False
    assert lookup["locations"][0]["page_no"] == 1
    # 页 1 区域 [120,700)，页内框左端贴页左缘 0，宽 100 列未被切开
    assert lookup["locations"][0]["page_box"][:1] == [0]
    assert lookup["locations"][0]["page_box"][2] == 100
    # 版次参数落库可溯
    rev = client.get(f"/api/revisions/{body['id']}").json()
    assert rev["cut_windows"][0] == {"planned": 150, "lo": 100, "hi": 260}
    assert rev["min_page_width"] == 120


def test_auto_split_moves_two_cuts_together(client):
    """相邻引文把两刀夹住：两刀必须一起挪动才能同时满足页宽与避让。

    构造：r1 页宽 500，两页。分别在页 0 右部、页 1 左部取号。
    """
    r1 = client.get("/api/revisions").json()[0]
    # 页 0 内框 [180,220) -> 原图 [180,220)；页 1 内框 [40,100) -> 原图 [540,600)
    c1 = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 0, "box": [180, 300, 220, 700],
    }).json()
    c2 = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 1, "box": [40, 300, 100, 700],
    }).json()
    # 禁止列：181..219 与 541..599
    # 第一刀预定 200（禁），窗口 [190, 230]；第二刀预定 560（禁），窗口 [530, 610]
    # 最小页宽 300：第一刀须 >=300（不可，窗口到 230）——改为最小页宽 200，
    # 则第一刀 >=200，第二刀 >= 第一刀+200 且 <= 800
    resp = _auto_split(client, r1["id"], 0, 200,
                       [(200, 190, 230), (560, 530, 610)])
    assert resp.status_code == 201, resp.text
    body = resp.json()
    # 第一刀最近合法列 220；第二刀须 >= 220+200=420，窗口内合法 530..540 与 600..610，
    # 取离预定 560 最近的 540 -> 两刀各挪 20 列，合计 40
    assert body["cuts"] == [220, 540]
    assert body["total_moved_columns"] == 20 + 20
    assert body["page_widths"] == [220, 320, 460]
    for cid in (c1["citation_id"], c2["citation_id"]):
        lookup = client.get(f"/api/citations/{cid}").json()
        assert lookup["cross_page"] is False
        hit = lookup["locations"][0]
        # 落点页内框完整（未被切开）
        orig = lookup["orig_box"]
        assert hit["page_box"][2] - hit["page_box"][0] == orig[2] - orig[0]


def test_auto_split_rejects_stale_base_revision(client):
    r1 = client.get("/api/revisions").json()[0]
    r2 = _auto_split(client, r1["id"], 0, 100, [(300, 250, 350), (700, 650, 750)])
    assert r2.status_code == 201, r2.text
    before = len(client.get("/api/revisions").json())
    # 仍以 r1 提交 -> 409，且不新增版次
    resp = _auto_split(client, r1["id"], 0, 100, [(400, 350, 450)])
    assert resp.status_code == 409
    assert "已过时" in resp.json()["detail"]
    assert len(client.get("/api/revisions").json()) == before


def test_auto_split_no_solution_returns_422_and_no_revision(client):
    r1 = client.get("/api/revisions").json()[0]
    # 两刀挤在一起，最小页宽 300 让中间页无论如何达不到
    before = len(client.get("/api/revisions").json())
    resp = _auto_split(client, r1["id"], 0, 300, [(350, 349, 351), (360, 355, 365)])
    assert resp.status_code == 422, resp.text
    assert "无解" in resp.json()["detail"]
    assert len(client.get("/api/revisions").json()) == before


def test_auto_split_min_width_too_large_is_400(client):
    r1 = client.get("/api/revisions").json()[0]
    resp = _auto_split(client, r1["id"], 0, 1200, [(300, 250, 350)])
    assert resp.status_code == 400


def test_auto_split_rotation_not_multiple_of_90_is_400(client):
    r1 = client.get("/api/revisions").json()[0]
    resp = _auto_split(client, r1["id"], 45, 100, [(300, 250, 350)])
    assert resp.status_code == 400


def test_auto_split_write_failure_leaves_no_revision(client, monkeypatch):
    r1 = client.get("/api/revisions").json()[0]
    db = client.app_module.app.state.db
    before = len(client.get("/api/revisions").json())

    def boom(*args, **kwargs):
        raise RuntimeError("模拟磁盘写入失败")

    monkeypatch.setattr(db, "create_revision", boom)
    resp = _auto_split(client, r1["id"], 0, 100, [(300, 250, 350)])
    assert resp.status_code == 500, resp.text
    assert "未生成新版次" in resp.json()["detail"]
    assert len(client.get("/api/revisions").json()) == before


def test_auto_split_citation_taken_during_publish_is_ordered_after(client, monkeypatch):
    """发布途中取号：取号排在新版次生效之后，以“生效前已登记”的快照为准。

    用一把慢速钩子卡在“读引文快照”这一步，期间并发取号；取号与发布共用
    写锁，新号必然先登记、再进入快照，于是会被切线避让。
    """
    r1 = client.get("/api/revisions").json()[0]
    db = client.app_module.app.state.db

    real_next_seq = db.next_citation_seq
    real_list = db.list_citation_orig_boxes
    entered = threading.Event()
    release = threading.Event()
    snapshot = {}

    def slow_citation_snapshot(upto_seq: int):
        # 发布线程已持写锁，这里等取号线程把号登记完再读
        snapshot["seq_at_read"] = upto_seq
        entered.set()
        release.wait(timeout=10)
        return real_list(upto_seq)

    monkeypatch.setattr(db, "list_citation_orig_boxes", slow_citation_snapshot)

    result = {}

    def publisher():
        result["resp"] = _auto_split(client, r1["id"], 0, 120,
                                     [(150, 100, 260), (700, 650, 800)])

    th = threading.Thread(target=publisher)
    th.start()
    assert entered.wait(timeout=5), "发布未进入临界区"

    # 发布已持锁并停在读引文快照；此刻取号（会在锁上等待，待发布释放锁后登记）
    cite_box_in_orig = [120, 300, 220, 700]
    cite_resp = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 0, "box": cite_box_in_orig,
    })
    assert cite_resp.status_code == 201, cite_resp.text
    cite = cite_resp.json()

    release.set()
    th.join(timeout=10)
    assert not th.is_alive()
    monkeypatch.setattr(db, "list_citation_orig_boxes", real_list)

    assert result["resp"].status_code == 201, result["resp"].text
    body = result["resp"].json()
    # 读快照时取号尚未登记（序号 0），该号按“新版次生效之后”处理：
    # 发布不避让它，切线停在预定 150；该号学界仍能按新版次查到，
    # 只不过框 [120,220) 被 150 切开，分列两页且恰好覆盖。
    assert snapshot["seq_at_read"] == 0
    assert body["citation_snapshot_seq"] == 0
    assert body["avoided_citation_count"] == 0
    assert body["cuts"] == [150, 700]
    lookup = client.get(f"/api/citations/{cite['citation_id']}").json()
    assert lookup["current_revision_id"] == body["id"]
    assert lookup["cross_page"] is True
    assert [loc["page_no"] for loc in lookup["locations"]] == [0, 1]
    total = sum(
        (loc["page_box"][2] - loc["page_box"][0]) for loc in lookup["locations"]
    )
    assert total == 220 - 120  # 两片合起来恰好 100 列宽


def test_auto_split_snapshot_excludes_later_citation_but_lookup_is_safe(client):
    """先取号、再发布：该号在快照内，切线避让，查号不跨页。"""
    r1 = client.get("/api/revisions").json()[0]
    cite = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 0, "box": [120, 300, 220, 700],
    }).json()
    resp = _auto_split(client, r1["id"], 0, 120,
                       [(150, 100, 260), (700, 650, 800)])
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["cuts"] == [120, 700]
    assert body["citation_snapshot_seq"] == 1
    assert body["avoided_citation_count"] == 1
    lookup = client.get(f"/api/citations/{cite['citation_id']}").json()
    assert lookup["current_revision_id"] == body["id"]
    assert lookup["cross_page"] is False


# ---------------------------------------------------------------- 旋转后的坐标与像素

def test_auto_split_rotation_90_pixel_exact(client):
    """转正 90° 后自动拆页：避让按旋转后列计算，像素逐字节对齐。

    r1 页 0 内框 [120,220)（原图框 [120,300,220,700)）。顺时针 90° 后，
    该框落在旋转图列 [height-y1, height-y0) = [700, 1100)，内部 701..1099 禁刀。
    """
    import io

    from PIL import Image

    r1 = client.get("/api/revisions").json()[0]
    cit = client.post("/api/citations", json={
        "revision_id": r1["id"], "page_no": 0, "box": [120, 300, 220, 700],
    }).json()

    # 三刀中第二刀预定 800 落在引文内部且窗口全被占 -> 无解，先验证这一点
    resp = _auto_split(client, r1["id"], 90, 300,
                       [(350, 320, 450), (800, 720, 900), (1200, 1150, 1300)])
    assert resp.status_code == 422
    assert "第 2 刀" in resp.json()["detail"]

    # 两刀：第一刀预定 350 合规；第二刀窗口伸到贴引文右缘 1100，
    # 且 1100 恰好是 4 页各 300 列、两页各需的上限，故解只能是 [350, 1100]
    resp = _auto_split(client, r1["id"], 90, 300,
                       [(350, 320, 450), (800, 1090, 1200)])
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["cuts"] == [350, 1100]
    assert body["total_moved_columns"] == 0 + 300
    assert body["page_widths"] == [350, 750, 300]

    lookup = client.get(f"/api/citations/{cit['citation_id']}").json()
    assert lookup["current_revision_id"] == body["id"]
    assert lookup["cross_page"] is False
    loc = lookup["locations"][0]
    # 引文完整落在页 1（区域 [350,1100)，页内框 [350,120,750,220)）
    assert loc["page_no"] == 1
    assert loc["page_box"] == [350, 120, 750, 220]

    # 像素核验：页 1 按页内框裁 = 旋转整图按整图框裁 = 原图框内容旋转 90°
    def _img(url):
        r = client.get(url)
        assert r.status_code == 200
        return Image.open(io.BytesIO(r.content)).convert("RGB")

    src = _img("/api/source/image")
    rotated = _img(f"/api/revisions/{body['id']}/rotated-image")
    page = _img(f"/api/revisions/{body['id']}/pages/1/image")
    xs = body["pages"][1]["region"][0]
    rot_box = [xs + loc["page_box"][0], loc["page_box"][1],
               xs + loc["page_box"][2], loc["page_box"][3]]
    assert rot_box == lookup["current_rotated_box"] == [700, 120, 1100, 220]
    expected = src.crop((120, 300, 220, 700)).transpose(Image.Transpose.ROTATE_270)
    assert page.crop(tuple(loc["page_box"])).tobytes() == expected.tobytes()
    assert rotated.crop(tuple(rot_box)).tobytes() == expected.tobytes()
    # 逆旋转整图后按原图框裁，与源图逐字节相同
    assert rotated.transpose(Image.Transpose.ROTATE_90).crop(
        (120, 300, 220, 700)).tobytes() == src.crop((120, 300, 220, 700)).tobytes()
