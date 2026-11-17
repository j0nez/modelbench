"""T01: load_tasks and save_tasks."""

import json

import pytest
from support import task
from todo.errors import StorageError
from todo.storage import load_tasks, save_tasks

TASKS = [task(1, "Buy milk"), task(2, "Pay rent", done=True, priority="high", due="2026-03-01")]


def test_a_missing_file_loads_as_an_empty_list(tmp_path):
    assert load_tasks(tmp_path / "tasks.json") == []
    assert load_tasks(str(tmp_path / "tasks.json")) == []


def test_saved_tasks_load_back_equal(tmp_path):
    path = tmp_path / "tasks.json"
    save_tasks(path, TASKS)
    assert load_tasks(path) == TASKS


def test_the_path_may_be_a_str(tmp_path):
    path = str(tmp_path / "tasks.json")
    save_tasks(path, TASKS)
    assert load_tasks(path) == TASKS


def test_the_file_is_a_json_array_of_the_tasks(tmp_path):
    path = tmp_path / "tasks.json"
    save_tasks(path, TASKS)
    assert json.loads(path.read_text(encoding="utf-8")) == TASKS


def test_a_file_written_as_plain_json_loads(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([task(3, "Café", due="2026-04-02")], ensure_ascii=False), encoding="utf-8")
    assert load_tasks(path) == [task(3, "Café", due="2026-04-02")]


def test_an_empty_list_saves_and_loads(tmp_path):
    path = tmp_path / "tasks.json"
    save_tasks(path, [])
    assert path.exists() and load_tasks(path) == []


def test_saving_replaces_what_the_file_held(tmp_path):
    path = tmp_path / "tasks.json"
    save_tasks(path, TASKS)
    save_tasks(path, [task(9, "Only one")])
    assert load_tasks(path) == [task(9, "Only one")]


@pytest.mark.parametrize("text", ["not json", "[1, 2", "{'id': 1}"])
def test_a_file_that_is_not_json_raises_storage_error(tmp_path, text):
    path = tmp_path / "tasks.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(StorageError):
        load_tasks(path)


@pytest.mark.parametrize("text", ['{"id": 1}', '"tasks"', "42", "null"])
def test_json_that_is_not_a_list_raises_storage_error(tmp_path, text):
    path = tmp_path / "tasks.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(StorageError):
        load_tasks(path)
