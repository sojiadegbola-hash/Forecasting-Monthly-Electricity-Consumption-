"""
Extract monthly data from NERC quarterly and annual report PDFs.

  From QUARTERLY reports (appendix "Energy Received and Billed by DisCos", monthly columns):
      -> data/input/disco_energy.csv        energy_offtake_gwh (= energy received), energy_billed_gwh
      -> data/input/disco_customers.csv     registered / metered customers (metering-status table)
  From ANNUAL reports (appendix tables with one row per month):
      -> data/input/national_monthly.csv    generation, energy sent out, available / transmission capacity,
                                             stranded capacity by constraint (where published)

Usage
  1. Put the PDFs in  data/nerc_pdfs/   (any file names; damaged PDFs are repaired automatically)
  2. python extract_nerc_reports.py
  3. Check data/input/extraction_log.csv - one line per PDF with what was found and any warnings.

Rules
  * NERC revises the previous quarter in each new report: figures from the NEWER report win.
  * Rows you typed by hand for other months are kept.
  * Reports before ~2018/Q4 publish DisCo energy by QUARTER only; those are logged as "quarterly only".
  * Every row keeps its source report and page, for the data-availability statement.

Tested layouts: 2019Q1-Q4 (quarter totals + months, or Jan-Dec + annual total), 2021Q3 (months only),
2022Q3-2025Q3 (offtake and billed side by side, split or truncated row names). Annual: 2017, 2018, 2022, 2024.

Needs:  pip install pdfplumber pypdf
"""
import calendar
import re
from collections import Counter
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pdfplumber

import config as C

PDF_DIR = C.DATA / "nerc_pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

ALIASES = {
    "abuja": "Abuja", "aedc": "Abuja", "benin": "Benin", "bedc": "Benin", "eko": "Eko", "ekedc": "Eko",
    "enugu": "Enugu", "eedc": "Enugu", "ibadan": "Ibadan", "ibedc": "Ibadan", "ikeja": "Ikeja", "ie": "Ikeja",
    "ikeja electric": "Ikeja", "jos": "Jos", "jedc": "Jos", "kaduna": "Kaduna", "kaedco": "Kaduna",
    "kano": "Kano", "kedco": "Kano", "port harcourt": "Port Harcourt", "p/harcourt": "Port Harcourt",
    "p/h": "Port Harcourt", "ph": "Port Harcourt", "harcourt": "Port Harcourt", "phed": "Port Harcourt", "phedc": "Port Harcourt",
    "yola": "Yola", "yedc": "Yola",
}
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
MONTH_TOKEN = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\*?\.?\*?(?=\s|$)")
NUM = re.compile(r"(?<![\w.%/])-?\d[\d,]*(?:\.\d+)?(?![\d%])")


def to_float(s):
    return float(s.replace(",", ""))


CANON = sorted(set(ALIASES.values()))


def disco_name(raw):
    key = re.sub(r"\s+", " ", raw.strip().lower().rstrip(".:"))
    if key in ALIASES:
        return ALIASES[key]
    # Some PDFs drop the first glyph of a name ("aduna", "ano", "os"): accept a unique suffix match
    if 2 <= len(key) <= 12 and key.isalpha():
        hits = [c for c in CANON if c.lower().endswith(key) and len(c) - len(key) == 1]
        if len(hits) == 1:
            return hits[0]
    return None


# ----------------------------------------------------------------------------------------------
# Opening PDFs (with repair)
# ----------------------------------------------------------------------------------------------
def page_texts(path):
    """Return (plain_texts, layout_texts, note). Repairs damaged PDFs via pypdf if needed."""
    def read(p):
        with pdfplumber.open(p) as pdf:
            return ([pg.extract_text() or "" for pg in pdf.pages],
                    [pg.extract_text(layout=True) or "" for pg in pdf.pages])
    import pypdf
    try:
        n_pages = len(pypdf.PdfReader(str(path), strict=False).pages)
    except Exception:
        n_pages = None
    try:
        plain, lay = read(path)
        if n_pages is None or len(plain) >= n_pages:
            return plain, lay, ""
    except Exception:
        pass
    try:
        r = pypdf.PdfReader(str(path), strict=False)
        w = pypdf.PdfWriter()
        for pg in r.pages:
            w.add_page(pg)
        tmp = Path(tempfile.gettempdir()) / f"repaired_{path.name}"
        w.write(str(tmp))
        return (*read(tmp), "damaged PDF repaired")
    except Exception as e:
        return [], [], f"could not open PDF ({e.__class__.__name__})"


QWORDS = ["FIRST", "SECOND", "THIRD", "FOURTH"]


def report_period(text, fname):
    """(year, quarter) of a report; quarter 0 = annual report.
    Order: file name (several patterns) -> the MOST FREQUENT 'nth QUARTER yyyy' phrase in the text
    (page headers are sometimes copied from an older report) -> 'Annual Report yyyy'."""
    f = fname.replace("-", "_")
    for rx, order in ((r"(20\d{2})\s*_?\s*Q([1-4])", "yq"), (r"Q([1-4])\s*_*\s*(20\d{2})", "qy")):
        m = re.search(rx, f, re.I)
        if m:
            y, q = (m.group(1), m.group(2)) if order == "yq" else (m.group(2), m.group(1))
            return int(y), int(q)
    m = re.search(r"(First|Second|Third|Fourth)_?Quarter\D{0,12}(20\d{2})", f, re.I)
    if m:
        return int(m.group(2)), QWORDS.index(m.group(1).upper()) + 1
    if re.search(r"Annual", f, re.I):
        m = re.search(r"(20\d{2})", f)
        if m:
            return int(m.group(1)), 0
    hits = re.findall(r"(FIRST|SECOND|THIRD|FOURTH)\s+QUARTER\s+(?:OF\s+)?(\d{4})", text, re.I)
    if hits:
        (qw, y), _ = Counter((q.upper(), y) for q, y in hits).most_common(1)[0]
        return int(y), QWORDS.index(qw) + 1
    m = re.search(r"Annual\s+Report[^\d]{0,20}(\d{4})|(\d{4})\s+Annual\s+Report", text[:5000], re.I)
    if m:
        return int(next(g for g in m.groups() if g)), 0
    return 0, 0


# ----------------------------------------------------------------------------------------------
# Row reconstruction for layout text (handles names split over two lines, e.g. "Port" / "Harcourt")
# ----------------------------------------------------------------------------------------------
def _split_name(line):
    m = NUM.search(line)
    pct = re.search(r"\d+(\.\d+)?%", line)
    cut = min([x.start() for x in (m, pct) if x] or [len(line)])
    return line[:cut].strip(), line[cut:] if cut < len(line) else ""


def logical_rows(layout_text):
    """Yield (name, numbers_string) per table row, merging split rows by overlaying columns."""
    lines = [l.rstrip() for l in layout_text.splitlines()]
    i = 0
    while i < len(lines):
        l = lines[i]
        name, rest = _split_name(l)
        has_num = bool(NUM.search(rest))
        # A bare name fragment ("Port", "All") followed by number lines -> merge block
        if name and not has_num and re.fullmatch(r"[A-Za-z/ .]+", name) and len(name.split()) <= 2 \
                and i + 1 < len(lines) and not _split_name(lines[i + 1])[0] and NUM.search(lines[i + 1]):
            if disco_name(name):                      # "Abuja" then its numbers on the next line
                yield name, lines[i + 1]
                i += 2
                continue
            block, names, j = [l], [name], i + 1
            while j < len(lines) and j <= i + 3:
                nm, rs = _split_name(lines[j])
                block.append(lines[j])
                if nm:
                    names.append(nm)
                    break
                j += 1
            width = max(len(b) for b in block)
            canvas = [" "] * width
            for b in block:
                nm_b, _ = _split_name(b)
                start = b.find(nm_b) + len(nm_b) if nm_b else 0
                for k, ch in enumerate(b):
                    if k >= start and ch != " ":
                        canvas[k] = ch
            yield " ".join(names), "".join(canvas)
            i = j + 1
            continue
        if name and has_num and not disco_name(name) and i + 1 < len(lines):
            nxt_name, nxt_rest = _split_name(lines[i + 1])
            if nxt_name and not NUM.search(nxt_rest) and disco_name(f"{name} {nxt_name}"):
                yield f"{name} {nxt_name}", rest
                i += 2
                continue
        yield name, rest
        i += 1


def numbers(s):
    s = re.sub(r"-?\d+(\.\d+)?\s*%", " ", s)              # drop percentages
    return [to_float(x) for x in NUM.findall(s)]


# ----------------------------------------------------------------------------------------------
# Monthly DisCo energy table (quarterly reports)
# ----------------------------------------------------------------------------------------------
def month_header(lines):
    """Ordered, de-duplicated month numbers from the last header line with >= 3 month names."""
    best = None
    for l in lines:
        if len(MONTH_TOKEN.findall(l)) >= 3:      # restore month names whose first glyph ("J") was lost
            l = re.sub(r"(?<![A-Za-z])an\b", "Jan", l)
            l = re.sub(r"(?<![A-Za-z])une?\b", "Jun", l)
            l = re.sub(r"(?<![A-Za-z])uly?\b", "Jul", l)
        toks = [MONTHS[t[:3].lower()] for t in MONTH_TOKEN.findall(l)]
        if len(toks) >= 3:
            best = toks
    if not best:
        return []
    seen, out = set(), []
    for t in best:
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def assign_years(months, end_year, end_month):
    """Walk back from the report's last month, decrementing the year when crossing January."""
    out, y = [None] * len(months), end_year
    for k in range(len(months) - 1, -1, -1):
        if k < len(months) - 1 and months[k] > months[k + 1]:
            y -= 1
        out[k] = y
    # sanity: if the table's last month is not the report's last month, shift year so it is <= report end
    if months and months[-1] > end_month:
        out = [v - 1 for v in out]
    return out


def parse_energy_page(layout_text, rep_year, rep_q):
    lines = layout_text.splitlines()
    first_row = next((k for k, l in enumerate(lines) if disco_name(_split_name(l)[0] or "x")), None)
    if first_row is None:
        return [], "no DisCo rows"
    months = month_header(lines[:first_row + 1])
    if len(months) < 3:
        return [], "month header not found"
    end_m = 3 * rep_q if rep_q else 12
    nm = len(months)
    # Prefer explicit "YYYY/Qn" labels in the header (one per 3-month block, in order)
    head = " ".join(lines[:first_row])
    labels = list(dict.fromkeys((int(y), int(q)) for y, q in re.findall(r"(20\d{2})\s*/\s*Q\s*([1-4])", head)))
    if nm % 3 == 0 and len(labels) == nm // 3 and all(
            months[3 * i] == 3 * (q - 1) + 1 for i, (y, q) in enumerate(labels)):
        years = [labels[i // 3][0] for i in range(nm)]
    else:
        years = assign_years(months, rep_year, end_m)

    out, skipped = [], 0
    # walk merged rows, tracking section headings in order
    kind = None
    for name, rest in logical_rows(layout_text):
        low = name.lower()
        rec = re.search(r"energy\s+(received|offtake|off-take)", low)
        bil = "energy billed" in low
        if rec and bil:
            kind = "both"; continue
        if rec:
            kind = "energy_offtake_gwh"; continue
        if bil:
            kind = "energy_billed_gwh"; continue
        if re.search(r"efficiency|collection|revenue|remittance|invoice", low):
            kind = None; continue
        d = disco_name(name) if name else None
        if kind is None or d is None:
            continue
        v = numbers(rest)
        n = len(v)
        if kind == "both" and 2 * nm <= n <= 2 * nm + 2:            # + efficiency columns without "%"
            series = {"energy_offtake_gwh": v[:nm], "energy_billed_gwh": v[nm:2 * nm]}
        elif kind != "both" and n == nm:
            series = {kind: v}
        elif kind != "both" and n == nm + 1:                       # months + annual total
            series = {kind: v[:nm]}
        elif kind != "both" and nm % 3 == 0 and n == nm + nm // 3:  # 3 months + quarter total per block
            vals = []
            for b in range(nm // 3):
                blk = v[4 * b:4 * b + 4]
                if abs(blk[3] - sum(blk[:3])) <= max(3, 0.01 * blk[3]):      # months, then total
                    vals += blk[:3]
                elif abs(blk[0] - sum(blk[1:])) <= max(3, 0.01 * blk[0]):    # total, then months
                    vals += blk[1:]
                else:
                    vals = None
                    break
            if vals is None:
                skipped += 1
                continue
            series = {kind: vals}
        else:
            skipped += 1
            continue
        for k_, vals in series.items():
            for mo, yr, val in zip(months, years, vals):
                out.append(dict(disco=d, year=yr, month=mo, kind=k_, value=val))
    note = f"{skipped} rows not matched" if skipped else None
    return out, (note if out else "table rows not parsed")


# ----------------------------------------------------------------------------------------------
# Customers (quarterly reports)
# ----------------------------------------------------------------------------------------------
def parse_customers(text):
    """Metering status/progress table -> registered and metered customers at a month end.
    Handles 'as of June 2019' and 'as at 2021/Q3' / 'as of 2022 Q4' / 'as at the end of 2022/Q3'."""
    m = re.search(r"Table\s+\d+:\s*(?:Customers?\s+)?Metering\s+(?:Status|Progress)[^\n]*?as\s+(?:of|at)\s+"
                  r"(?:the\s+end\s+of\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s+)?([A-Za-z]+)\.?,?\s*(\d{4})", text, re.I)
    if m and m.group(1)[:3].lower() in MONTHS:
        month, year = MONTHS[m.group(1)[:3].lower()], int(m.group(2))
    else:
        m = re.search(r"Table\s+\d+:\s*Metering\s+(?:Progress|Status)[^\n]*?(20\d{2})\s*/?\s*Q([1-4])", text, re.I)
        if not m:
            return []
        year, month = int(m.group(1)), 3 * int(m.group(2))
    rows = []
    for name, rest in logical_rows(text[m.start():]):
        d = disco_name(name) if name else None
        v = numbers(rest)
        if d and len(v) >= 2 and v[0] >= 1000 and v[1] >= 1000 and v[1] <= v[0]:
            rows.append(dict(disco=d, year=year, month=month,
                             registered_customers=int(v[0]), metered_customers=int(v[1])))
        if len(rows) == 11:
            break
    return rows


# ----------------------------------------------------------------------------------------------
# National monthly tables (annual reports): one row per month name, years in column groups
# ----------------------------------------------------------------------------------------------
NATIONAL_TABLES = [
    # (title regex, matched on the "Table X.n:" line plus the next line; column groups in order)
    (r"Available\s+Capacity.*Energy\s+Generated.*Sent\s+Out",
     ["available_capacity_mw", "available_units", "generation_avg_mw", "sent_out_avg_mw"]),
    (r"available\s+capacity,?\s+available\s+units\s+and\s+synchronised\s+units",
     ["available_capacity_mw", "available_units", "synchronised_units"]),
    (r"transmission\s+capacity,?\s+energy\s+generated\s+and\s+energy\s+sent\s+out",
     ["transmission_capacity_mw", "generation_avg_mw", "sent_out_avg_mw"]),
    (r"Available\s+Capacity,?\s+Energy\s+Generated\s+and\s+Energy\s+Delivered",
     ["available_capacity_mw", "generation_avg_mw", "sent_out_avg_mw"]),     # 2025 annual, Table D.1
    (r"Stranded\s+Generation\s+Capacity",
     ["stranded_gas_mw", "stranded_distribution_mw", "stranded_transmission_mw", "stranded_water_mw"]),
]
FULL_MONTH = re.compile(r"^\s*(January|February|March|April|May|June|July|August|September|October|November|December)\b",
                        re.I)


def parse_collapses(layout_text):
    """'Number of System Collapses' table: rows '<year> Total Collapse <Jan..Dec> <Total>' and 'Partial Collapse ...'."""
    if not re.search(r"System\s+Collapses", layout_text, re.I):
        return []
    out, year = [], None
    for l in layout_text.splitlines():
        m = re.match(r"^\s*(2\s?0\s?\d\s?\d)?\s*(Total|Partial)\s+Collapses?\s+(.*)$", l, re.I)   # "2 019" happens
        if not m:
            continue
        year = int(m.group(1).replace(" ", "")) if m.group(1) else year
        v = numbers(m.group(3))
        if year is None or len(v) < 12:
            continue
        kind = "total_collapses" if m.group(2).lower() == "total" else "partial_collapses"
        for mo in range(12):
            out.append(dict(year=year, month=mo + 1, var=kind, value=v[mo]))
    return out


def parse_national_page(layout_text, rep_year):
    out, notes = parse_collapses(layout_text), []
    lines = layout_text.splitlines()
    for k, l in enumerate(lines):
        if not re.search(r"Table\s+[A-Z]\.\d+", l):
            continue
        title = re.sub(r"\s+", " ", l + " " + (lines[k + 1] if k + 1 < len(lines) else ""))
        groups = next((g for rx, g in NATIONAL_TABLES if re.search(rx, title, re.I)), None)
        if groups is None:
            continue
        years, rows = None, []
        for row in lines[k + 1:k + 45]:
            if rows and re.search(r"Table\s+[A-Z]\.\d+", row):
                break
            ys = [int(y) for y in re.findall(r"\b(20[1-3]\d)\b", row)]
            if years is None and len(ys) >= 2 and not FULL_MONTH.match(row):
                years = list(dict.fromkeys(ys))
                continue
            fm = FULL_MONTH.match(row)
            if fm:
                rows.append((MONTHS[fm.group(1)[:3].lower()], numbers(row[fm.end():])))
            elif rows and re.search(r"Average|Total", row, re.I):
                break
        if not rows:
            continue
        if years is None:                      # single-year table
            years = [rep_year]
        g = len(groups)
        for mo, v in rows:
            if len(v) != g * len(years):
                notes.append(f"{groups[0]}… month {mo}: {len(v)} values, expected {g * len(years)}")
                continue
            for gi, col in enumerate(groups):
                for yi, y in enumerate(years):
                    out.append(dict(year=y, month=mo, var=col, value=v[gi * len(years) + yi]))
    return out, notes


# ----------------------------------------------------------------------------------------------
def process(pdf_path):
    log = dict(file=pdf_path.name, report="", energy_rows=0, customer_rows=0, national_rows=0, warnings="")
    plain, layout, note = page_texts(pdf_path)
    warns = [note] if note else []
    if not plain:
        log["warnings"] = "; ".join(warns)
        return [pd.DataFrame()] * 3 + [log]
    yr, q = report_period("\n".join(plain), pdf_path.name)
    log["report"] = f"{yr}Q{q}" if q else f"{yr} annual"
    src = f"NERC {yr} Q{q} quarterly report" if q else f"NERC {yr} annual report"
    order = yr * 10 + (q or 5)        # annual report counts as newer than that year's Q4 report

    energy, cust, nat = [], [], []
    quarterly_only = False
    for i, (t, lt) in enumerate(zip(plain, layout), 1):
        if re.search(r"Energy\s+(Received|Offtake|Off-take)\s+and\s+(Energy\s+)?Billed|Monthly\s+Energy\s+(Received|Offtake)"
                     r"|Energy\s+(Offtake|Received)\s*\(GWh\)[^\n]*Energy\s+Billed\s*\(GWh\)", t, re.I) \
                and not re.search(r"₦|N['’]?\s*Billion", t):
            if MONTH_TOKEN.search(t) and q:
                rows, err = parse_energy_page(lt, yr, q)
                for r in rows:
                    r["page"] = i
                energy += rows
                if err and err != "no DisCo rows":          # "no DisCo rows" = table-of-contents page
                    warns.append(f"p{i}: {err}")
            elif re.search(r"Per\s+Quarter|by\s+Quarter|Quarterly\s+and\s+Annual|20\d\d\s+Quarters", t, re.I):
                quarterly_only = True
        if q and re.search(r"Table\s+\d+:\s*(Customers?\s+)?Metering\s+(Status|Progress)", t, re.I):
            for r in parse_customers(lt):
                r["page"] = i
                cust.append(r)
        if not q and re.search(r"Table\s+[A-Z]\.\d", t) and (
                re.search(FULL_MONTH.pattern, lt, re.I | re.M) or re.search(r"System\s+Collapses", t, re.I)):
            rows, notes = parse_national_page(lt, yr)
            for r in rows:
                r["page"] = i
            nat += rows
            warns += [f"p{i}: {n}" for n in notes]

    if not energy and quarterly_only:
        warns.append("DisCo energy published by quarter only (no monthly table)")

    e = pd.DataFrame(energy)
    if not e.empty:
        e = e.pivot_table(index=["disco", "year", "month"], columns="kind", values="value", aggfunc="last") \
             .reset_index()
        pages = pd.DataFrame(energy).groupby(["disco", "year", "month"]).page.first().reset_index()
        e = e.merge(pages, on=["disco", "year", "month"])
        e["source"] = src
        e["table_or_page"] = "monthly energy table, p." + e.page.astype(str)
        e["report_order"] = order
        e = e.drop(columns="page")
        # sanity check: billed must not exceed received
        if {"energy_offtake_gwh", "energy_billed_gwh"} <= set(e.columns):
            bad = e[e.energy_billed_gwh > e.energy_offtake_gwh * 1.02]
            if len(bad):
                warns.append(f"{len(bad)} rows with billed > received (check columns)")
    c = pd.DataFrame(cust)
    if not c.empty:
        c["source"] = src + ", metering status table p." + c.page.astype(str)
        c["report_order"] = order
        c = c.drop(columns="page")
    n = pd.DataFrame(nat)
    if not n.empty:
        n = n.pivot_table(index=["year", "month"], columns="var", values="value", aggfunc="last").reset_index()
        n["source"] = src + " (appendix monthly tables)"
        n["report_order"] = order

    log.update(energy_rows=len(e), customer_rows=len(c), national_rows=len(n), warnings="; ".join(warns))
    return e, c, n, log


def merge_into(path, new, keys):
    if new.empty:
        return
    new = new.sort_values("report_order").groupby(keys, as_index=False).last()   # newest report wins, per column
    new = new.drop(columns="report_order")
    if path.exists():
        old = pd.read_csv(path)
        old = old.set_index(keys)
        upd = new.set_index(keys)
        for col in upd.columns:
            if col not in old.columns:
                old[col] = pd.NA
        old = old.astype(object)
        old.update(upd.astype(object))                       # overwrite only cells the new data provides
        missing = upd.index.difference(old.index)
        out = pd.concat([old, upd.loc[missing]]).reset_index()
    else:
        out = new
    out = out.sort_values(keys).reset_index(drop=True)
    out.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(C.ROOT)}: {len(out)} rows")


def main():
    pdfs = sorted(PDF_DIR.glob("*.pdf")) + [Path(a) for a in sys.argv[1:] if a.lower().endswith(".pdf")]
    if not pdfs:
        print(f"Put NERC report PDFs in {PDF_DIR} and run again.")
        return
    E, Cu, N, L = [], [], [], []
    for p in pdfs:
        print("Reading", p.name, "...", flush=True)
        e, c, n, log = process(p)
        E.append(e); Cu.append(c); N.append(n); L.append(log)
        print(f"   {log['report']}: energy {log['energy_rows']}, customers {log['customer_rows']}, "
              f"national {log['national_rows']}" + (f"  NOTE: {log['warnings']}" if log["warnings"] else ""))

    def cat(frames):
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame()
        # combine per key with the newest report winning, column by column
        return pd.concat(frames, ignore_index=True)

    allE = cat(E)
    if not allE.empty and "energy_offtake_gwh" in allE:
        rev = allE.groupby(["disco", "year", "month"]).agg(
            reports=("source", "nunique"), offtake_min=("energy_offtake_gwh", "min"),
            offtake_max=("energy_offtake_gwh", "max"), sources=("source", lambda x: " | ".join(sorted(set(x)))))
        rev = rev[rev.reports > 1]
        rev["diff_pct"] = (100 * (rev.offtake_max - rev.offtake_min) / rev.offtake_min).round(1)
        rev = rev[rev.diff_pct > 2].sort_values("diff_pct", ascending=False)
        rev.to_csv(C.INPUT / "revision_check.csv")
        print(f"  {len(rev)} DisCo-months differ by >2% between reports (newest kept): data/input/revision_check.csv")
    merge_into(C.INPUT / "disco_energy.csv", allE, ["disco", "year", "month"])
    merge_into(C.INPUT / "disco_customers.csv", cat(Cu), ["disco", "year", "month"])
    nat = cat(N)
    if not nat.empty:
        # convert average MW to monthly energy (GWh) = MW x hours in month / 1000
        hrs = nat.apply(lambda r: 24 * calendar.monthrange(int(r.year), int(r.month))[1], axis=1)
        for mw, gwh in (("generation_avg_mw", "grid_generation_gwh"), ("sent_out_avg_mw", "grid_sent_out_gwh")):
            if mw in nat:
                nat[gwh] = (nat[mw] * hrs / 1000).round(1)
        if "total_collapses" in nat:
            nat["grid_collapses"] = nat["total_collapses"].fillna(0) + nat.get("partial_collapses", 0).fillna(0)
            nat.loc[nat["total_collapses"].isna(), "grid_collapses"] = pd.NA
        merge_into(C.INPUT / "national_monthly.csv", nat, ["year", "month"])
    pd.DataFrame(L).to_csv(C.INPUT / "extraction_log.csv", index=False)
    print("  log: data/input/extraction_log.csv")


if __name__ == "__main__":
    main()
