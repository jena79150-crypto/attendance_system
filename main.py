from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import html
import json
import os
import subprocess
import sys
import uuid
from urllib.parse import quote

from daily_attendance import (
    MIN_WORK_HOURS,
    create_registration_status,
    get_dashboard_data,
    get_registration_status,
    init_database,
    update_registration_status,
)


BASE_DIR = Path(__file__).resolve().parent
UI_HTML = BASE_DIR / "dashboard.html"
UI_CSS = BASE_DIR / "dashboard.css"
HOST = "127.0.0.1"
PORT = 8000


def esc(value):
    return html.escape(str(value or ""))


def chart_bounds(values):
    clean = [float(v or 0) for v in values]
    maximum = max(clean) if clean else 0
    return maximum if maximum > 0 else 1


def render_bar_chart(days):
    max_value = chart_bounds([day["present"] for day in days] + [day["completed"] for day in days])
    labels = []
    groups = []

    for index, day in enumerate(days):
        x = 54 + index * 68
        present_height = 170 * day["present"] / max_value
        completed_height = 170 * day["completed"] / max_value
        groups.append(
            f'<rect x="{x}" y="{214 - present_height:.1f}" width="22" height="{present_height:.1f}" rx="4" class="bar-present"></rect>'
            f'<rect x="{x + 26}" y="{214 - completed_height:.1f}" width="22" height="{completed_height:.1f}" rx="4" class="bar-completed"></rect>'
        )
        labels.append(f'<text x="{x + 24}" y="242" text-anchor="middle">{esc(day["label"])}</text>')

    if not days:
        groups.append('<text x="330" y="126" text-anchor="middle" class="empty-chart">No attendance data</text>')

    return f"""
    <svg viewBox="0 0 760 270" role="img" aria-label="Daily present and completed bar chart">
      <line x1="38" y1="214" x2="730" y2="214" class="axis"></line>
      <line x1="38" y1="30" x2="38" y2="214" class="axis"></line>
      {''.join(groups)}
      {''.join(labels)}
    </svg>
    """


def render_line_chart(days):
    if not days:
        return """
        <svg viewBox="0 0 760 270" role="img" aria-label="Average hours line chart">
          <text x="380" y="136" text-anchor="middle" class="empty-chart">No completed OUT records</text>
        </svg>
        """

    max_value = chart_bounds([day["avg_hours"] for day in days])
    points = []
    dots = []
    labels = []

    for index, day in enumerate(days):
        x = 54 + index * 68
        y = 214 - (170 * day["avg_hours"] / max_value)
        points.append(f"{x + 24:.1f},{y:.1f}")
        dots.append(
            f'<circle cx="{x + 24:.1f}" cy="{y:.1f}" r="5" class="line-dot"></circle>'
            f'<text x="{x + 24:.1f}" y="{y - 12:.1f}" text-anchor="middle" class="value-label">{day["avg_hours"]:.1f}h</text>'
        )
        labels.append(f'<text x="{x + 24}" y="242" text-anchor="middle">{esc(day["label"])}</text>')

    return f"""
    <svg viewBox="0 0 760 270" role="img" aria-label="Average daily hours line chart">
      <line x1="38" y1="214" x2="730" y2="214" class="axis"></line>
      <line x1="38" y1="30" x2="38" y2="214" class="axis"></line>
      <polyline points="{' '.join(points)}" class="trend-line"></polyline>
      {''.join(dots)}
      {''.join(labels)}
    </svg>
    """


def render_table_rows(rows):
    table_rows = []
    for row in rows:
        status = esc(row["status"]).lower()
        table_rows.append(
            "<tr>"
            f"<td>{esc(row['student_name'])}</td>"
            f"<td>{esc(row['date'])}</td>"
            f"<td>{esc(row['in_time']) or '-'}</td>"
            f"<td>{esc(row['out_time']) or '-'}</td>"
            f"<td>{esc(row['work_duration'])}</td>"
            f'<td><span class="status status-{status}">{esc(row["status"])}</span></td>'
            "</tr>"
        )

    if not table_rows:
        table_rows.append('<tr><td colspan="6" class="empty-table">No records for this filter.</td></tr>')

    return "".join(table_rows)


def render_registration_status(session_id):
    status = get_registration_status(session_id) if session_id else None
    if not status:
        return ""

    state = esc(status.get("status", "pending"))
    message = esc(status.get("message", "Registration pending."))
    captures = int(status.get("captures") or 0)
    required = int(status.get("required_captures") or 3)
    student = esc(status.get("student_name", ""))
    return (
        f'<div class="registration-status registration-{state}" data-registration-session="{esc(session_id)}">'
        f"<strong>Registration {state}</strong>"
        f"<span>{student}: {message}</span>"
        f"<small>Captured {captures}/{required}</small>"
        "</div>"
    )


def fill_template(template, values):
    page = template
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", str(value))
    return page


def launch_feature(script_name, extra_args=None):
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        return False, f"{script_name} was not found."

    command = [sys.executable, "-B", str(script_path)]
    if extra_args:
        command.extend(extra_args)
    kwargs = {"cwd": str(BASE_DIR)}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE

    try:
        subprocess.Popen(command, **kwargs)
    except Exception as exc:
        return False, f"Could not start {script_name}: {exc}"
    return True, f"{script_name} started. Use the camera window to continue."


def read_form(handler):
    length = int(handler.headers.get("Content-Length", "0") or "0")
    body = handler.rfile.read(length).decode("utf-8") if length else ""
    return {key: values[0] for key, values in parse_qs(body).items()}


def render_dashboard(filters):
    data = get_dashboard_data(
        date_filter=filters.get("date") or None,
        start_date=filters.get("start") or None,
        end_date=filters.get("end") or None,
    )
    template = UI_HTML.read_text(encoding="utf-8")
    return fill_template(
        template,
        {
            "date_value": esc(filters.get("date", "")),
            "start_value": esc(filters.get("start", "")),
            "end_value": esc(filters.get("end", "")),
            "students": data["stats"]["students"],
            "present": data["stats"]["present"],
            "completed": data["stats"]["completed"],
            "avg_hours": f"{data['stats']['avg_hours']:.1f}",
            "min_hours": MIN_WORK_HOURS,
            "message": esc(filters.get("message", "")),
            "message_class": "notice visible" if filters.get("message") else "notice",
            "registration_status": render_registration_status(filters.get("registration_session", "")),
            "bar_chart": render_bar_chart(data["daily"]),
            "line_chart": render_line_chart(data["daily"]),
            "table_rows": render_table_rows(data["records"]),
        },
    )


class DashboardHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/start/register":
            form = read_form(self)
            student_name = form.get("student_name", "").strip()
            if not student_name:
                self.redirect_with_message("Enter student name before registration.")
                return
            session_id = uuid.uuid4().hex
            create_registration_status(session_id, student_name)
            started, message = launch_feature("register_face.py", ["--name", student_name, "--auto", "--session", session_id])
            if not started:
                update_registration_status(session_id, "failed", message, 0, 3)
            self.redirect_with_message(message, registration_session=session_id)
            return

        if parsed.path == "/start/attendance":
            _, message = launch_feature("daily_attendance.py")
            self.redirect_with_message(message)
            return

        self.send_error(404, "Action not found")

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/dashboard.css":
            self.send_response(200)
            self.send_header("Content-Type", "text/css; charset=utf-8")
            self.end_headers()
            self.wfile.write(UI_CSS.read_bytes())
            return

        if parsed.path == "/api/dashboard":
            params = parse_qs(parsed.query)
            payload = get_dashboard_data(
                date_filter=params.get("date", [""])[0] or None,
                start_date=params.get("start", [""])[0] or None,
                end_date=params.get("end", [""])[0] or None,
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload, default=str).encode("utf-8"))
            return

        if parsed.path == "/api/registration":
            params = parse_qs(parsed.query)
            payload = get_registration_status(params.get("session", [""])[0]) or {}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload, default=str).encode("utf-8"))
            return

        if parsed.path != "/":
            self.send_error(404, "Page not found")
            return

        params = parse_qs(parsed.query)
        filters = {
            "date": params.get("date", [""])[0],
            "start": params.get("start", [""])[0],
            "end": params.get("end", [""])[0],
            "message": params.get("message", [""])[0],
            "registration_session": params.get("registration_session", [""])[0],
        }
        page = render_dashboard(filters)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))

    def redirect_with_message(self, message, registration_session=None):
        self.send_response(303)
        location = f"/?message={quote(message)}"
        if registration_session:
            location += f"&registration_session={quote(registration_session)}"
        self.send_header("Location", location)
        self.end_headers()


def main():
    init_database()
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"Dashboard running at http://{HOST}:{PORT}")
    print("Use register_face.py to add students and daily_attendance.py to mark IN/OUT.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
