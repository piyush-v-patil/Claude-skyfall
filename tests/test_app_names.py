"""Misheard app names: the matcher must fix most slips and must NEVER rewrite a command that was right.

The cases are realistic speech-to-text slips on a 60-app PC (sound-alikes, split or joined words, spelled-out
letters), plus a larger set of commands that must come out exactly as they went in.
"""
from __future__ import annotations

import pytest

import app_names
import quick_commands as qc
from voice_input import vocabulary_prompt

APPS = ['Google Chrome', 'Microsoft Edge', 'Mozilla Firefox', 'Brave', 'Spotify', 'Visual Studio Code', 'Notepad',
 'Calculator', 'Excel', 'Word', 'PowerPoint', 'Outlook', 'OneNote', 'OneDrive', 'Discord', 'Steam', 'Slack',
 'Zoom Workplace', 'WhatsApp', 'Telegram Desktop', 'Microsoft Teams', 'OBS Studio', 'VLC media player', 'Paint',
 'Task Manager', 'File Explorer', 'Windows Terminal', 'Command Prompt', 'Adobe Photoshop 2026', 'Adobe Acrobat',
 'Notion', 'Obsidian', 'Figma', 'Postman', 'Docker Desktop', 'GitHub Desktop', 'PyCharm', 'Android Studio',
 '7-Zip File Manager', 'WinRAR', 'Snipping Tool', 'Camera', 'Photos', 'Settings', 'Microsoft Store', 'Calendar',
 'Clock', 'Xbox', 'Epic Games Launcher', 'Battle.net', 'Netflix', 'Sticky Notes', 'Windows Media Player',
 'Remote Desktop Connection', 'Cursor', 'Blender', 'Audacity', 'Git Bash']
ALIASES = ['chrome', 'edge', 'vs code', 'vscode', 'code', 'teams', 'word', 'excel', 'powerpoint', 'outlook', 'calc',
 'notes', 'terminal', 'task manager', 'file explorer', 'explorer', 'settings', 'cmd', 'github', 'git', 'google',
 'youtube', 'spotify', 'paint', 'camera', 'photos', 'clock', 'calendar', 'store', 'xbox', 'notepad', 'zoom',
 'steam', 'slack', 'notion', 'figma', 'cursor', 'blender', 'obsidian', 'onedrive', 'edge browser']

MISHEARD = [('open crow', 'Google Chrome'), ('open crome', 'Google Chrome'), ('open chrom', 'Google Chrome'),
 ('open spot a fire', 'Spotify'), ('open spotty fie', 'Spotify'), ('open spot if I', 'Spotify'),
 ('open note pad', 'Notepad'), ('open notebad', 'Notepad'), ('start no pad', 'Notepad'),
 ('open eggs cell', 'Excel'), ('open exel', 'Excel'), ('open ex sell', 'Excel'), ('open accel', 'Excel'),
 ('open dis cord', 'Discord'), ('open discard', 'Discord'), ('launch this cord', 'Discord'),
 ('open V S code', 'Visual Studio Code'), ('open visual studio cod', 'Visual Studio Code'),
 ('open visual studio coat', 'Visual Studio Code'), ('start the s code', 'Visual Studio Code'),
 ('open power point', 'PowerPoint'), ('open power pint', 'PowerPoint'), ('open one drive', 'OneDrive'),
 ('open won drive', 'OneDrive'), ('open on drive', 'OneDrive'), ('open one note', 'OneNote'),
 ('open won note', 'OneNote'), ('open out look', 'Outlook'), ('open outlock', 'Outlook'),
 ('start autlook', 'Outlook'), ('open stem', 'Steam'), ('open steem', 'Steam'), ('open slak', 'Slack'),
 ('switch to slac', 'Slack'), ('open zoomm', 'Zoom Workplace'), ('open zoon', 'Zoom Workplace'),
 ('open whats up', 'WhatsApp'), ("open what's app", 'WhatsApp'), ('open watsap', 'WhatsApp'),
 ('open tele gram', 'Telegram Desktop'), ('open telegraph', 'Telegram Desktop'),
 ('open teems', 'Microsoft Teams'), ('open O B S', 'OBS Studio'), ('open o b s studio', 'OBS Studio'),
 ('open V L C', 'VLC media player'), ('open vlc player', 'VLC media player'),
 ('open V L C media player', 'VLC media player'), ('open task manger', 'Task Manager'),
 ('open tusk manager', 'Task Manager'), ('open file explora', 'File Explorer'),
 ('open files explorer', 'File Explorer'), ('open window terminal', 'Windows Terminal'),
 ('open termnal', 'Windows Terminal'), ('open comand prompt', 'Command Prompt'),
 ('open photo shop', 'Adobe Photoshop 2026'), ('open a crow bat', 'Adobe Acrobat'),
 ('open ob sidian', 'Obsidian'), ('open fig ma', 'Figma'), ('open post man', 'Postman'),
 ('open postmen', 'Postman'), ('open doctor desktop', 'Docker Desktop'), ('open pie charm', 'PyCharm'),
 ('open pie charm', 'PyCharm'), ('open android studios', 'Android Studio'), ('open win rar', 'WinRAR'),
 ('open snippin tool', 'Snipping Tool'), ('open sniping tool', 'Snipping Tool'),
 ('open epic game launcher', 'Epic Games Launcher'), ('open batel net', 'Battle.net'),
 ('open net flicks', 'Netflix'), ('open sticky note', 'Sticky Notes'), ('open curse or', 'Cursor'),
 ('open blendr', 'Blender'), ('open audacitee', 'Audacity'), ('open get bash', 'Git Bash'),
 ('close crow', 'Google Chrome'), ('switch to dis cord', 'Discord'), ('go to spot a fire', 'Spotify'),
 ('open crow and search for cats', 'Google Chrome'), ('open spot a fire and play focus music', 'Spotify'),
 ('open eggs cell and make a table', 'Excel'), ('open note pad and type hello', 'Notepad'),
 ('type hello in note pad', 'Notepad'), ('type the report using eggs cell', 'Excel'),
 ('write a message in dis cord', 'Discord')]

MUST_STAY = ['open chrome', 'launch spotify', 'open discord', 'open vs code', 'open powerpoint', 'launch steam',
 'open slack', 'open zoom', 'open obs studio', 'open file explorer', 'open windows terminal',
 'open command prompt', 'open acrobat', 'open notion', 'open notion', 'open obsidian', 'open figma',
 'open github', 'open snipping tool', 'open netflix', 'open blender', 'open a audacity', 'open git bash',
 'open chrome', 'open google chrome', 'open edge', 'open spotify', 'open notepad', 'open excel', 'open word',
 'open discord', 'open vs code', 'open visual studio code', 'open teams', 'open zoom', 'open steam',
 'open settings', 'open task manager', 'open file explorer', 'open the calculator', 'open my downloads folder',
 'open the door', 'open a new tab', 'open this file', 'open that link', 'open the window', 'open it',
 'open a new window', 'open my documents', 'open the menu', 'open the page', 'open some music',
 'open the email', 'open another tab', 'open recent files', 'open up the settings', 'open a document',
 'start the timer', 'start a new game', 'start the meeting', 'start the music', 'start over', 'start typing',
 'run the test', 'run the script', 'run a search', 'run the program', 'run away', 'close the window',
 'close this tab', 'close the tab', 'close it', 'close that', 'close all windows', 'switch to the next tab',
 'switch to my desktop', 'switch to the last window', 'go to the top', 'go to the next page',
 'go to google dot com', 'go to settings', 'go to the bottom of the page', 'focus on the text box',
 'launch the game', 'launch a new window', 'quit the game', 'open slack and send a message',
 'open youtube and search for cats', 'open chrome and go to github', 'search for cheap flights',
 'type hello world', 'scroll down', 'volume up', 'what is the weather today', 'write a note about the meeting',
 'click the send button', 'play my focus playlist', 'pause the music', 'type my name in the box',
 'search for pizza in the browser', 'write an email in outlook', 'put it in the folder',
 'save it in my documents', 'do it in a minute', 'meet in the middle', 'in the morning', 'using the mouse',
 'using your voice', 'type it in the box', 'look in the drawer', 'show me in a table', 'write it in a list',
 'type this in a new line', 'search in the page', 'save this in the cloud', 'wait in line',
 'do it using shortcuts', 'open the drawer', 'open a book', 'open source projects', 'open hours',
 'run into trouble', 'start fresh', 'open mail', 'open photos', 'open camera', 'open calendar', 'open clock',
 'open store', 'open paint', 'open docker', 'open epic games', 'open battle net', 'open remote desktop',
 'open seven zip', 'open photoshop', 'open media player', 'open 7 zip', 'open cursor', 'open blender',
 'open obsidian', 'open notion', 'open figma', 'open xbox', 'open onedrive', 'open note', 'open code',
 'open edge browser', 'open terminal', 'open cmd']


@pytest.fixture(scope="module")
def index() -> app_names.NameIndex:
    idx = app_names.NameIndex()
    idx.rebuild(APPS, ALIASES)
    return idx


def test_no_command_that_was_right_is_ever_rewritten(index: app_names.NameIndex) -> None:
    wrong = [(t, index.fix(t).text) for t in MUST_STAY if index.fix(t).changed]
    assert wrong == []


def test_most_misheard_names_are_fixed_and_none_to_the_wrong_app(index: app_names.NameIndex) -> None:
    wrong, hit = [], 0
    for said, want in MISHEARD:
        fix = index.fix(said)
        if fix.changes and fix.changes[0][1] == want:
            hit += 1
        elif fix.changes:
            wrong.append((said, fix.changes[0][1], want))
    assert wrong == []
    assert hit / len(MISHEARD) >= 0.88, f"fixed {hit} of {len(MISHEARD)}"


def test_the_original_words_are_kept_for_claude(index: app_names.NameIndex) -> None:
    fix = index.fix("open dis cord and say hi")
    assert fix.text == "open Discord and say hi"
    assert fix.heard_as == "open dis cord and say hi"
    assert index.fix("open discord").heard_as is None


def test_learned_corrections_are_left_to_their_own_path(index: app_names.NameIndex) -> None:
    idx = app_names.NameIndex()
    idx.rebuild(APPS, ALIASES)
    idx.skip = {app_names.compact("dis cord")}
    assert not idx.fix("open dis cord").changed


def test_without_rapidfuzz_the_standard_library_gives_the_same_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_names, "_fuzz", None)
    idx = app_names.NameIndex()
    idx.rebuild(APPS, ALIASES)
    assert idx.fix("open note pad").text == "open Notepad"
    assert not [t for t in MUST_STAY if idx.fix(t).changed]


def test_quick_commands_rebuilds_its_names_when_the_app_list_changes() -> None:
    q = qc.QuickCommands()
    assert not q.fix_names("open dis cord").changed          # nothing installed: nothing to fix toward
    q.apps = [qc.AppEntry("Discord", "id1")]
    assert q.fix_names("open dis cord").text == "open Discord"
    q.set_vocab("Figma, Grafana")
    assert q.fix_names("open grafanna").text == "open Grafana"


def test_a_learned_voice_correction_wins_over_the_matcher() -> None:
    q = qc.QuickCommands()
    q.apps = [qc.AppEntry("Discord", "id1"), qc.AppEntry("Disk Cleanup", "id2")]
    q.configure("", "dis cord = Disk Cleanup")
    assert not q.fix_names("open dis cord").changed


def test_whisper_prompt_puts_the_users_own_words_last() -> None:
    prompt = vocabulary_prompt("Figma, Jira", ["Discord", "figma", "Spotify"])
    assert prompt == "Discord, Spotify, Figma, Jira."
    assert vocabulary_prompt("", []) == ""


def test_closing_needs_a_closer_match_than_opening() -> None:
    from app_names import DESTRUCTIVE_MIN, VERB_MIN  # noqa: PLC0415

    assert DESTRUCTIVE_MIN > VERB_MIN
