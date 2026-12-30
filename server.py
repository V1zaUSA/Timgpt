#!/usr/bin/env python3
"""Поисковый сервер для «Мини ИИ». Запускается в Termux на телефоне, нужен только Python.

    python server.py
"""
import html, ipaddress, json, re, socket, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8787
SITE = 'https://v1zausa.github.io'  # только этому сайту разрешено читать ответы
AGENT = 'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Mobile Safari/537.36'


def public(url):
    """Страницы открываем только из интернета, не из домашней сети."""
    u = urllib.parse.urlparse(url)
    if u.scheme not in ('http', 'https') or not u.hostname:
        return False
    try:
        return all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(u.hostname, None))
    except (OSError, ValueError):
        return False


class Safe(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, newurl) if public(newurl) else None


opener = urllib.request.build_opener(Safe)


def get(url, timeout):
    req = urllib.request.Request(url, headers={'User-Agent': AGENT, 'Accept-Language': 'ru,en;q=0.8'})
    with opener.open(req, timeout=timeout) as r:
        if 'html' not in r.headers.get('Content-Type', ''):
            return ''
        return r.read(600_000).decode(r.headers.get_content_charset() or 'utf-8', 'replace')


class Results(HTMLParser):
    """Разбирает страницу результатов DuckDuckGo (обычную и облегчённую)."""
    def __init__(self):
        super().__init__()
        self.items, self.field, self.tag = [], None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get('class') or '').split()
        if tag == 'a' and ('result__a' in cls or 'result-link' in cls):
            link = a.get('href') or ''
            query = urllib.parse.parse_qs(urllib.parse.urlparse(link).query)
            link = query.get('uddg', [link])[0]
            if 'duckduckgo.com/y.js' in link:  # реклама
                return
            self.items.append({'title': '', 'text': '', 'link': link})
            self.field, self.tag = 'title', tag
        elif self.items and ('result__snippet' in cls or 'result-snippet' in cls):
            self.field, self.tag = 'text', tag

    def handle_endtag(self, tag):
        if tag == self.tag:
            self.field = None

    def handle_data(self, data):
        if self.field:
            self.items[-1][self.field] += data


def search(query):
    q = urllib.parse.quote_plus(query)
    for url in ('https://html.duckduckgo.com/html/?kl=ru-ru&q=' + q, 'https://lite.duckduckgo.com/lite/?kl=ru-ru&q=' + q):
        try:
            p = Results()
            p.feed(get(url, 6))
            if p.items:
                return p.items[:5]
        except Exception as e:
            print('поиск:', e)
    return []


def page_text(url):
    """Основной текст страницы: абзацы без меню и скриптов."""
    try:
        if not public(url):
            return ''
        body = re.sub(r'(?is)<(script|style|nav|header|footer|aside)\b.*?</\1>', ' ', get(url, 4))
        paragraphs = (html.unescape(re.sub(r'<[^>]+>', ' ', p)) for p in re.findall(r'(?is)<p\b[^>]*>(.*?)</p>', body))
        return ' '.join(' '.join(p.split()) for p in paragraphs if len(p.strip()) > 60)[:700]
    except Exception:
        return ''


def answer(query):
    items = search(query)
    with ThreadPoolExecutor(2) as pool:  # читаем две первые страницы целиком, а не только описания
        for item, text in zip(items[:2], pool.map(page_text, [i['link'] for i in items[:2]])):
            if text:
                item['text'] = text
    for i in items:
        i['title'], i['text'] = ' '.join(i['title'].split()), ' '.join(i['text'].split())
    return items


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query).get('q', [''])[0][:300]
        if url.path != '/search' or not query:
            return self.reply(200, {'ok': 'сервер работает'})
        items = answer(query)
        self.reply(200 if items else 502, {'items': items} if items else {'error': 'ничего не найдено'})

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', SITE)
        self.end_headers()
        self.wfile.write(body)


def address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(('8.8.8.8', 80))
            return s.getsockname()[0]
        except OSError:
            return '127.0.0.1'


if __name__ == '__main__':
    print(f'Сервер запущен. Впишите в настройки приложения:  {address()}:{PORT}')
    ThreadingHTTPServer(('0.0.0.0', PORT), Handler).serve_forever()
