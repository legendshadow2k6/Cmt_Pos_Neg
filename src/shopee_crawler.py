"""
Lấy bình luận (đánh giá) của một sản phẩm Shopee từ đường link.

Cách làm: mở trang sản phẩm bằng Playwright (trình duyệt thật), lắng nghe các
response của API "get_ratings" mà chính trang web gọi, rồi đọc JSON từ đó.
Cách này ổn định hơn parse HTML vì tên class của Shopee hay đổi.

Chưa đăng nhập thì trình duyệt mở trang login và CHỜ (tối đa 10 phút, không
tự tắt). Chỉ khi phát hiện đã đăng nhập mới vào trang sản phẩm lấy bình luận.
Phiên đăng nhập được lưu trong thư mục shopee_profile/ nên các lần sau không
cần đăng nhập lại.

Cài đặt:
    pip install playwright
    playwright install chromium
"""

import os
import re
import time

from playwright.sync_api import sync_playwright

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROFILE_DIR = os.path.join(BASE_DIR, "shopee_profile")


# ==========================================
# 1. TÁCH shopid / itemid TỪ LINK
# ==========================================

def parse_shopee_url(url: str):
    """
    Hỗ trợ:
      https://shopee.vn/Ten-san-pham-i.123456.7890123
      https://shopee.vn/product/123456/7890123
    Trả về (shopid, itemid) dạng chuỗi.
    """
    url = (url or "").strip()
    m = (re.search(r"i\.(\d+)\.(\d+)", url)
         or re.search(r"/product/(\d+)/(\d+)", url))
    if not m:
        raise ValueError(
            "Link Shopee không hợp lệ. Cần dạng "
            "'shopee.vn/ten-san-pham-i.<shopid>.<itemid>' "
            "(link rút gọn shope.ee hãy mở ra rồi copy link đầy đủ)."
        )
    return m.group(1), m.group(2)


# ==========================================
# 2. XỬ LÝ JSON TRẢ VỀ TỪ API
# ==========================================

def extract_comments_from_json(payload: dict):
    """
    Lấy danh sách (id, nội dung, số sao) từ JSON của get_ratings.
    Dùng .get() nhiều lớp vì cấu trúc có thể khác nhau giữa các phiên bản API.
    """
    data = (payload or {}).get("data") or {}
    ratings = data.get("ratings") or []
    results = []
    for r in ratings:
        text = (r.get("comment") or "").strip()
        if not text:
            continue
        results.append({
            "id": r.get("cmtid") or r.get("orderid") or text,
            "text": re.sub(r"\s+", " ", text),
            "stars": r.get("rating_star"),
        })
    return results


# ==========================================
# 3. KIỂM TRA / CHỜ ĐĂNG NHẬP
# ==========================================

LOGIN_URL = "https://shopee.vn/buyer/login"
LOGIN_TIMEOUT = 600   # giây: tối đa 10 phút để bạn đăng nhập (kể cả OTP/captcha)


def _is_logged_in(context) -> bool:
    """
    Đã đăng nhập khi có cookie phiên (SPC_U / SPC_ST) với giá trị thật.
    Khách chưa đăng nhập thường có SPC_U = "-" hoặc không có cookie này.
    """
    try:
        cookies = context.cookies("https://shopee.vn")
    except Exception:
        return False

    for c in cookies:
        if c["name"] in ("SPC_U", "SPC_ST"):
            if c.get("value") and c["value"] not in ("-", '"-"'):
                return True
    return False


def _browser_closed(context) -> bool:
    try:
        return len(context.pages) == 0
    except Exception:
        return True


def _wait_until(context, page, condition, timeout, timeout_msg):
    """
    Chờ tới khi condition() đúng, GIỮ NGUYÊN cửa sổ trình duyệt.
    Báo lỗi rõ ràng nếu người dùng tự đóng cửa sổ hoặc hết thời gian.
    """
    deadline = time.time() + timeout

    while time.time() < deadline:
        if condition():
            return
        if _browser_closed(context):
            raise RuntimeError(
                "Cửa sổ trình duyệt đã bị đóng trước khi đăng nhập xong."
            )
        try:
            page.wait_for_timeout(1000)   # vừa chờ vừa để Playwright xử lý sự kiện
        except Exception:
            # page hiện tại bị đóng/chuyển hướng: lấy tab còn lại
            if _browser_closed(context):
                raise RuntimeError(
                    "Cửa sổ trình duyệt đã bị đóng trước khi đăng nhập xong."
                )
            page = context.pages[-1]

    raise RuntimeError(timeout_msg)


def _ensure_logged_in(context, page):
    """Nếu chưa đăng nhập: mở trang login và chờ tới khi đăng nhập xong."""

    if _is_logged_in(context):
        return

    page.goto(LOGIN_URL, wait_until="domcontentloaded", timeout=60000)

    _wait_until(
        context, page,
        condition=lambda: _is_logged_in(context),
        timeout=LOGIN_TIMEOUT,
        timeout_msg=(
            "Hết thời gian chờ đăng nhập Shopee (10 phút). Hãy thử lại."
        ),
    )

    page.wait_for_timeout(2000)   # chờ Shopee lưu xong phiên


def login_shopee():
    """
    Chỉ để đăng nhập (làm 1 lần). Mở trình duyệt, chờ bạn đăng nhập xong
    rồi tự đóng. Trả về câu thông báo.
    """
    os.makedirs(PROFILE_DIR, exist_ok=True)

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            PROFILE_DIR, headless=False,
            viewport={"width": 1280, "height": 900}, locale="vi-VN",
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()

            if _is_logged_in(context):
                page.goto("https://shopee.vn", wait_until="domcontentloaded")
                return "✅ Đã đăng nhập Shopee từ trước, không cần làm lại."

            _ensure_logged_in(context, page)
            return "✅ Đăng nhập thành công. Giờ bạn có thể dán link sản phẩm."
        finally:
            try:
                context.close()
            except Exception:
                pass


# ==========================================
# 4. LẤY BÌNH LUẬN
# ==========================================

def fetch_shopee_comments(url: str, max_comments: int = 100):
    """
    Trả về list[dict] gồm: text, stars.

    Quy trình:
      1. Mở trình duyệt (có giao diện, dùng profile đã lưu).
      2. CHƯA đăng nhập -> hiện trang login và CHỜ (cửa sổ không tự tắt).
      3. Đăng nhập xong mới vào trang sản phẩm và lấy bình luận.
    """
    parse_shopee_url(url)  # link sai thì báo lỗi ngay, chưa mở trình duyệt

    collected = {}   # id -> {"text", "stars"} để loại trùng

    def on_response(response):
        if "get_ratings" not in response.url:
            return
        try:
            payload = response.json()
        except Exception:
            return
        for item in extract_comments_from_json(payload):
            collected.setdefault(item["id"], item)

    os.makedirs(PROFILE_DIR, exist_ok=True)

    with sync_playwright() as p:
        # headless=False: bắt buộc để bạn thấy và thao tác đăng nhập
        context = p.chromium.launch_persistent_context(
            PROFILE_DIR,
            headless=False,
            viewport={"width": 1280, "height": 900},
            locale="vi-VN",
        )

        try:
            page = context.pages[0] if context.pages else context.new_page()
            page.on("response", on_response)

            # ---- BƯỚC 1: bảo đảm đã đăng nhập TRƯỚC khi làm gì khác ----
            _ensure_logged_in(context, page)

            # ---- BƯỚC 2: vào trang sản phẩm ----
            page.goto(url, wait_until="domcontentloaded", timeout=60000)

            # Nếu vẫn bị đẩy về login/xác minh: chờ người dùng xử lý xong
            def _on_blocked_page():
                u = page.url
                return "login" in u or "verify" in u or "captcha" in u

            if _on_blocked_page():
                _wait_until(
                    context, page,
                    condition=lambda: not _on_blocked_page(),
                    timeout=LOGIN_TIMEOUT,
                    timeout_msg="Hết thời gian chờ đăng nhập/xác minh Shopee.",
                )
                page.goto(url, wait_until="domcontentloaded", timeout=60000)

            page.wait_for_timeout(3000)

            # ---- BƯỚC 3: cuộn để trang tải phần đánh giá ----
            for _ in range(6):
                page.mouse.wheel(0, 900)
                page.wait_for_timeout(700)

            # ---- BƯỚC 4: chuyển trang đánh giá tới khi đủ số lượng ----
            stagnant = 0
            while len(collected) < max_comments and stagnant < 3:
                before = len(collected)

                next_btn = page.locator("button.shopee-icon-button--right").first
                try:
                    if next_btn.count() == 0 or not next_btn.is_enabled():
                        break
                    next_btn.scroll_into_view_if_needed(timeout=3000)
                    next_btn.click(timeout=3000)
                except Exception:
                    break

                page.wait_for_timeout(1500)
                stagnant = stagnant + 1 if len(collected) == before else 0

            # ---- Dự phòng: không bắt được API thì đọc thẳng HTML ----
            if not collected:
                for el in page.locator(".shopee-product-rating__content").all():
                    text = re.sub(r"\s+", " ", el.inner_text()).strip()
                    if text:
                        collected.setdefault(
                            text, {"id": text, "text": text, "stars": None}
                        )
        finally:
            try:
                context.close()
            except Exception:
                pass

    comments = list(collected.values())[:max_comments]
    return [{"text": c["text"], "stars": c["stars"]} for c in comments]


# ==========================================
# TEST NHANH TRONG TERMINAL
# ==========================================

if __name__ == "__main__":
    link = input("Dán link sản phẩm Shopee: ").strip()
    result = fetch_shopee_comments(link, max_comments=30)
    print(f"\nLấy được {len(result)} bình luận:\n")
    for i, c in enumerate(result, 1):
        print(f"{i}. [{c['stars']}★] {c['text']}")
