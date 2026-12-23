"""Unit tests for the scalable 16-tool BM25 registry and real tools."""

from __future__ import annotations

import threading
from pathlib import Path

from agents.background_worker import build_default_task_manager
from agents.real_tools import NOTES_PATH


def test_bm25_tool_discovery_across_16_tools():
    mgr = build_default_task_manager()
    tools = mgr.list_tools()
    assert len(tools) >= 16, f"Expected >=16 tools, got {len(tools)}: {tools}"

    # Overview query returns categories cleanly (and handle_meta_command prints without KeyError)
    ov = mgr.get_tools("all")
    assert ov["total_tools"] >= 16
    assert "weather" in ov["categories"]
    assert "freight_and_logistics" in ov["categories"]
    s_res, is_a = mgr.handle_meta_command({"action": "TOOL", "name": "get_tools", "args": {"query": "all"}})
    assert s_res is not None and not is_a

    # Domain queries retrieve the exact right top tool + inline signature
    cases = [
        ("weather forecast Pune", "check_weather"),
        ("truck freight Dallas Atlanta", "find_loads"),
        ("multiply divide margin math", "calculate"),
        ("convert miles to kilometers", "convert_units"),
        ("what time is it in Tokyo clock", "get_time"),
        ("set a countdown alarm timer", "set_timer"),
        ("save a todo reminder note", "save_note"),
        ("mac battery cpu disk status", "system_status"),
        ("highway drive distance hours", "estimate_route"),
    ]
    for query, expected in cases:
        res = mgr.get_tools(query, top_k=5)
        names = [t["name"] for t in res["tools"]]
        assert expected in names[:2], f"Query {query!r} expected {expected!r} in top-2, got {names}"
        assert "sig" in res["tools"][0] and "(" in res["tools"][0]["sig"]


def test_find_loads_does_not_default_to_flatbed():
    mgr = build_default_task_manager()
    spec = mgr._specs["find_loads"]
    assert "equipment" not in spec.example_params
    assert "equipment?" in spec.signature

    # Run synchronously via fn with zero sleep check (cancel_event=Event())
    # Actually test directly on SAMPLE_LOAD_BOARD filtering by omitting sleep via short check:
    detail = mgr.get_tool_detail("find_loads")
    assert detail["parameters"]["required"] == ["origin", "destination"]


def test_real_local_tools_execute_cleanly(tmp_path, monkeypatch):
    import agents.real_tools as rt

    monkeypatch.setattr(rt, "NOTES_PATH", tmp_path / "notes.json")
    mgr = build_default_task_manager()
    ev = threading.Event()

    calc = mgr._specs["calculate"].fn({"expression": "2890 / 781"}, ev)
    assert abs(float(calc["result"]) - 3.7004) < 1e-3

    conv = mgr._specs["convert_units"].fn({"value": 100, "from_unit": "miles", "to_unit": "km"}, ev)
    assert "160.93" in conv["result"]

    tm = mgr._specs["get_time"].fn({"city": "Pune"}, ev)
    assert tm["timezone"] == "Asia/Kolkata" and tm["time"]

    saved = mgr._specs["save_note"].fn({"text": "Test voice reminder"}, ev)
    assert saved["saved"] is True
    read = mgr._specs["read_notes"].fn({}, ev)
    assert read["count"] == 1 and read["notes"][0]["text"] == "Test voice reminder"

    route = mgr._specs["estimate_route"].fn({"origin": "Dallas", "destination": "Atlanta"}, ev)
    assert "miles" in route["estimated_distance"] and route["hos_driving_days"] >= 1

    sys_st = mgr._specs["system_status"].fn({}, ev)
    assert "disk_free" in sys_st and "cpu_load_1m" in sys_st


def test_direct_registered_tool_tag_dispatches_parallel():
    results = []
    mgr = build_default_task_manager(on_result=lambda tid, name, res: results.append((tid, name, res)))
    # Simulate `<TOOL name="calculate" args='{"expression": "6 * 7"}' />` directly without execute wrapper
    sync_res, is_async = mgr.handle_meta_command({"action": "TOOL", "name": "calculate", "args": {"expression": "6 * 7"}})
    assert sync_res is None and is_async is True
    # Also simulate parallel second direct call
    sync_res2, is_async2 = mgr.handle_meta_command({"action": "TOOL", "name": "get_time", "args": {"city": "Pune"}})
    assert sync_res2 is None and is_async2 is True
    import time
    for _ in range(30):
        if len(results) >= 2:
            break
        time.sleep(0.05)
    names = {r[1] for r in results}
    assert names == {"calculate", "get_time"}, f"Expected both parallel tools to complete, got {results}"


def test_dynamic_tool_search_empty_on_unsupported_and_schemas_present():
    mgr = build_default_task_manager()

    # Unsupported actions must return tools=[] instead of falling back to random tools or book_load!
    for q in ("book a cab", "book taxi in pune", "order pizza", "flight booking mumbai pune", "book a hotel"):
        res = mgr.get_tools(q, top_k=5)
        assert res["tools"] == [], f"Expected empty tools for unsupported query {q!r}, got {res}"
        assert "note" in res

    # Freight load booking still works cleanly
    bl_res = mgr.get_tools("book freight load LD-4821", top_k=3)
    assert "book_load" in [t["name"] for t in bl_res["tools"]]

    # Flight info search (non-booking) returns web_search without book_load / search_files / deep_research
    fl_res = mgr.get_tools("flights mumbai to pune", top_k=5)
    fl_names = [t["name"] for t in fl_res["tools"]]
    assert fl_names == ["web_search"], f"Expected only web_search for flights info query, got {fl_names}"

    # Notes query returns only note tools (not set_timer!)
    n_res = mgr.get_tools("notes", top_k=5)
    n_names = [t["name"] for t in n_res["tools"]]
    assert set(n_names) == {"read_notes", "save_note"}, f"Expected only note tools, got {n_names}"

    # Current leader / weather queries must retrieve exact tools with BFCL-style args schemas
    w_res = mgr.get_tools("weather", top_k=3)
    assert w_res["tools"][0]["name"] == "check_weather"
    assert "location" in w_res["tools"][0]["args"]

    pm_res = mgr.get_tools("web search prime minister", top_k=3)
    pm_names = [t["name"] for t in pm_res["tools"]]
    assert "web_search" in pm_names[:2]
    assert "query" in next(t["args"] for t in pm_res["tools"] if t["name"] == "web_search")

    # Safe aliases + fuzzy token-overlap resolution (e.g. get_notes -> read_notes, get_world_time -> get_time, flight_search -> web_search)
    alias_res, alias_async = mgr.handle_meta_command(
        {"action": "TOOL", "name": "execute", "args": {"name": "get_notes", "params": {}}}
    )
    assert alias_res is None and alias_async is True
    assert mgr.resolve_tool_name("get_notes") == "read_notes"
    assert mgr.resolve_tool_name("get_weather") == "check_weather"
    assert mgr.resolve_tool_name("get_world_time") == "get_time"
    assert mgr.resolve_tool_name("flight_search") == "web_search"

    # Fuzzy resolution prioritizes tools returned by the immediately preceding get_tools() call
    mgr.get_tools("world time")
    assert mgr.resolve_tool_name("tokyo_local_time") == "get_time"
    # Unsupported consumer booking/messaging verbs are NEVER fuzzy-resolved
    assert mgr.resolve_tool_name("book_flight") == "book_flight"
    assert mgr.resolve_tool_name("send_email") == "send_email"

    # Unknown tool inside execute() or direct TOOL returns crisp sync error dict WITHOUT dumping all 16 tools
    for bad_cmd in (
        {"action": "TOOL", "name": "execute", "args": {"name": "book_flight", "params": {"from": "Mumbai"}}},
        {"action": "TOOL", "name": "book_flight", "args": {"from": "Mumbai"}},
    ):
        err_res, is_async = mgr.handle_meta_command(bad_cmd)
        assert not is_async and isinstance(err_res, dict) and "error" in err_res
        assert "available_tools" not in err_res
        assert "book flight" in err_res["error"].lower()


def test_clause_parser_does_not_split_timestamps():
    from agents.background_worker import ToolAwareClauseParser

    parser = ToolAwareClauseParser()
    out = []
    for piece in ["It's ", "4:", "32 PM ", "in Tokyo ", "right now."]:
        cls, _ = parser.feed(piece)
        out.extend(cls)
    cls, _ = parser.flush()
    out.extend(cls)
    assert out == ["It's 4:32 PM in Tokyo right now."], f"Unexpected clause split: {out}"


def test_clause_parser_and_tts_clean_preserve_four_digit_years():
    from agents.background_worker import ToolAwareClauseParser
    from audio.playback import clean_for_tts

    parser = ToolAwareClauseParser()
    out = []
    for piece in ["The Indian team won ", "the T20 World Cup ", "in 2026. ", "1. Next item."]:
        cls, _ = parser.feed(piece)
        out.extend(cls)
    cls, _ = parser.flush()
    out.extend(cls)
    joined = " ".join(out)
    assert "2026." in joined, f"4-digit year was stripped: {out}"
    assert "1." not in joined, f"Numbered list marker should still be stripped: {out}"

    cleaned = clean_for_tts("India won in 2026.\n2. Great match!")
    assert "2026." in cleaned
    assert "2." not in cleaned


def test_clause_parser_early_first_clause_flush_preserves_prosody():
    from agents.background_worker import ToolAwareClauseParser

    # Early comma flush after >=4 words on the very first clause
    p1 = ToolAwareClauseParser()
    cl1, _ = p1.feed("In Tokyo right now, ")
    assert cl1 == ["In Tokyo right now,"]
    # Second clause waits for full 7+ words on comma so prosody stays smooth
    cl2, _ = p1.feed("it is chilly, ")
    assert cl2 == []
    cl3, _ = p1.flush()
    assert cl3 == ["it is chilly,"]

    # Early conjunction flush splits cleanly BEFORE 'with ' (no dangling preposition!)
    p2 = ToolAwareClauseParser()
    cl_a, _ = p2.feed("It's currently clear skies in New York with ")
    assert cl_a == ["It's currently clear skies in New York"]
    cl_b, _ = p2.feed("a temperature of 12 degrees.")
    assert cl_b == ["with a temperature of 12 degrees."]


def test_wikidata_start_date_formatting():
    from agents.real_tools import _extract_wikidata_start_date, _format_wikidata_time

    assert _format_wikidata_time({"time": "+2026-07-20T00:00:00Z", "precision": 11}) == "July 20, 2026"
    assert _format_wikidata_time({"time": "+2026-07-00T00:00:00Z", "precision": 10}) == "July 2026"
    assert _format_wikidata_time({"time": "+2026-00-00T00:00:00Z", "precision": 9}) == "2026"
    assert _format_wikidata_time({}) is None

    stmt = {
        "qualifiers": {
            "P580": [
                {
                    "snaktype": "value",
                    "datavalue": {"value": {"time": "+2026-07-20T00:00:00Z", "precision": 11}},
                }
            ]
        }
    }
    assert _extract_wikidata_start_date(stmt) == "July 20, 2026"
    assert _extract_wikidata_start_date({"qualifiers": {"P580": [{"snaktype": "novalue"}]}}) is None
    assert _extract_wikidata_start_date({}) is None


def test_wiki_query_cleaning_and_local_time():
    from agents.real_tools import (
        _clean_wiki_search_query,
        _is_historical_or_date_query,
        tool_get_time,
    )

    assert _clean_wiki_search_query("when did queen elizabeth ii pass away") == "queen elizabeth ii death"
    assert _clean_wiki_search_query("exact date queen elizabeth ii died 2022") == "queen elizabeth ii death 2022"
    assert _clean_wiki_search_query("how many days since queen elizabeth ii died") == "queen elizabeth ii death"
    assert _is_historical_or_date_query("when did queen elizabeth ii pass away") is True
    assert _is_historical_or_date_query("exact date queen elizabeth ii died 2022") is True
    assert _is_historical_or_date_query("current prime minister of the uk") is False

    ev = threading.Event()
    for alias in ("", "local", "here", "my location"):
        t = tool_get_time({"city": alias}, ev)
        assert t["location"] == "local time"
        assert t["date"] and t["time"]


def test_web_search_markdown_strip_and_provider_cache(monkeypatch):
    import agents.real_tools as rt

    assert (
        rt._strip_markdown_citations(
            "Andy Burnham took office on July 20, 2026. ([gov.uk](https://www.gov.uk/pm?utm_source=openai))"
        )
        == "Andy Burnham took office on July 20, 2026."
    )
    assert rt._normalize_search_cache_key("  Who's the PM of UK?! ") == "who s the pm of uk"

    calls = {"n": 0}

    def _fake_openai(query, api_key, today_label, timeout=9.0):
        calls["n"] += 1
        return {
            "provider": "openai:gpt-5.4-nano",
            "answer": f"Verified answer for {query} as of {today_label}.",
        }

    rt._WEB_SEARCH_CACHE.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "openai")
    monkeypatch.setattr(rt, "_search_openai_responses", _fake_openai)

    ev = threading.Event()
    r1 = rt.tool_web_search({"query": "Prime Minister of the UK?"}, ev)
    assert r1["live"] is True
    assert r1["provider"] == "openai:gpt-5.4-nano"
    assert "Verified answer" in r1["answer"]
    assert not r1.get("cached")
    assert calls["n"] == 1

    # Immediate repeat (different punctuation/case) hits 120s cache with 0 extra API calls!
    r2 = rt.tool_web_search({"query": "prime minister of the uk"}, ev)
    assert r2.get("cached") is True
    assert calls["n"] == 1

    # force_refresh bypasses cache
    r3 = rt.tool_web_search({"query": "prime minister of the uk", "force_refresh": True}, ev)
    assert not r3.get("cached")
    assert calls["n"] == 2
    rt._WEB_SEARCH_CACHE.clear()


def test_web_search_fast_race_and_office_normalization(monkeypatch):
    import time
    import agents.real_tools as rt

    assert rt._normalize_office_search_query("when did the current UK Prime Minister come into power?") == (
        "United Kingdom Prime Minister"
    )
    assert rt._normalize_office_search_query("Who is the current Prime Minister of Norway?") == (
        "Prime Minister of Norway"
    )

    # Fast path wins race immediately when OpenAI is slower
    def _fast_hit(query, cancel_event):
        return {"provider": "wikidata:live_incumbent", "answer": "The current Prime Minister of Norway is Jonas Gahr Støre."}

    def _slow_openai(query, api_key, today_label, timeout=9.0):
        time.sleep(0.25)
        return {"provider": "openai:gpt-4o-mini", "answer": "Slow OpenAI answer."}

    rt._WEB_SEARCH_CACHE.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(rt, "_try_fast_knowledge_search", _fast_hit)
    monkeypatch.setattr(rt, "_search_openai_responses", _slow_openai)

    ev = threading.Event()
    t0 = time.monotonic()
    res = rt.tool_web_search({"query": "current Prime Minister of Norway"}, ev)
    elapsed = time.monotonic() - t0
    assert res["provider"] == "wikidata:live_incumbent"
    assert "Jonas Gahr Støre" in res["answer"]
    assert elapsed < 0.20, f"Fast path should have won race immediately, took {elapsed:.3f}s"

    # When fast path returns None, OpenAI running in parallel wins seamlessly with 0 penalty
    monkeypatch.setattr(rt, "_try_fast_knowledge_search", lambda q, ev: None)
    monkeypatch.setattr(
        rt,
        "_search_openai_responses",
        lambda q, k, t, timeout=9.0: {"provider": "openai:gpt-4o-mini", "answer": "OpenAI fallback won."},
    )
    res2 = rt.tool_web_search({"query": "current Prime Minister of Canada", "force_refresh": True}, ev)
    assert res2["provider"] == "openai:gpt-4o-mini"
    assert res2["answer"] == "OpenAI fallback won."
    rt._WEB_SEARCH_CACHE.clear()







