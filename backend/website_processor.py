
import os
import time
import socket
import ipaddress
from collections import deque
from urllib.parse import urlparse, urljoin, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

MAX_PAGES = int(os.getenv("WEBSITE_MAX_PAGES", "20"))
MAX_DEPTH = int(os.getenv("WEBSITE_MAX_DEPTH", "2"))
REQUEST_TIMEOUT = int(os.getenv("WEBSITE_TIMEOUT", "15"))
MAX_PAGE_SIZE = int(os.getenv("WEBSITE_MAX_PAGE_SIZE", str(2 * 1024 * 1024)))
REQUEST_DELAY = float(os.getenv("WEBSITE_REQUEST_DELAY", "1"))

USER_AGENT = "CustomerSupportRAGBot/1.0"


def validate_url(url):
    """Validate URL syntax and reject unsafe hosts."""

    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("Invalid URL.")

    parsed = urlparse(url.strip())

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are allowed.")

    if not parsed.hostname:
        raise ValueError("URL must contain a hostname.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not allowed.")

    if parsed.port not in (None, 80, 443):
        raise ValueError("Only standard HTTP/HTTPS ports are allowed.")

    hostname = parsed.hostname.lower().rstrip(".")

    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
    ):
        raise ValueError("Local network addresses are not allowed.")

    return hostname


def validate_public_host(hostname):
    """Reject private, loopback, reserved and non-public IP addresses."""

    try:
        addresses = socket.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM
        )
    except socket.gaierror:
        raise ValueError(f"Unable to resolve hostname: {hostname}")

    if not addresses:
        raise ValueError("Hostname did not resolve.")

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError(
                "Website resolves to a non-public IP address."
            )


def canonicalize_url(url):
    """Normalize a URL and remove its fragment."""

    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)

    path = parsed.path or "/"

    return parsed._replace(
        path=path,
        params="",
        query=parsed.query,
        fragment=""
    ).geturl()


def is_same_domain(url, original_hostname):
    """Allow only the exact original hostname."""

    try:
        hostname = validate_url(url)
        return hostname == original_hostname
    except ValueError:
        return False


def fetch_page(url, original_hostname, session):
    """
    Safely fetch a webpage.
    Redirects are followed manually and validated at each step.
    """

    current_url = url

    for _ in range(5):

        hostname = validate_url(current_url)

        if hostname != original_hostname:
            raise ValueError("Cross-domain redirect blocked.")

        validate_public_host(hostname)

        response = session.get(
            current_url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
            stream=True,
            headers={"User-Agent": USER_AGENT}
        )

        if response.status_code in (301, 302, 303, 307, 308):

            location = response.headers.get("Location")
            response.close()

            if not location:
                raise ValueError("Invalid redirect.")

            current_url = canonicalize_url(
                urljoin(current_url, location)
            )

            continue

        if response.status_code != 200:
            response.close()
            return None, None

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if "text/html" not in content_type:
            response.close()
            return None, None

        content_length = response.headers.get("Content-Length")

        if content_length:
            try:
                if int(content_length) > MAX_PAGE_SIZE:
                    response.close()
                    return None, None
            except ValueError:
                response.close()
                return None, None

        chunks = []
        total_size = 0

        try:
            for chunk in response.iter_content(chunk_size=16384):

                if not chunk:
                    continue

                total_size += len(chunk)

                if total_size > MAX_PAGE_SIZE:
                    return None, None

                chunks.append(chunk)

        finally:
            response.close()

        content = b"".join(chunks)

        encoding = response.encoding or "utf-8"

        html = content.decode(
            encoding,
            errors="replace"
        )

        return html, current_url

    raise ValueError("Too many redirects.")


def get_robots_parser(base_url, session):
    """Retrieve robots.txt for the original website."""

    robots_url = urljoin(base_url, "/robots.txt")

    parser = RobotFileParser()
    parser.set_url(robots_url)

    try:
        hostname = validate_url(robots_url)

        validate_public_host(hostname)

        response = session.get(
            robots_url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
            headers={"User-Agent": USER_AGENT}
        )

        if response.status_code == 404:
            parser.parse([])
            return parser

        if response.status_code != 200:
            raise ValueError(
                "Could not verify robots.txt; crawling stopped."
            )

        parser.parse(response.text.splitlines())
        return parser

    except requests.RequestException as error:
        raise ValueError(
            "Unable to retrieve robots.txt safely."
        ) from error


def extract_page_content(html):
    """Extract readable text and links from HTML."""

    soup = BeautifulSoup(html, "html.parser")

    # Remove irrelevant elements
    for element in soup([
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "header",
        "footer",
        "nav",
        "form"
    ]):
        element.decompose()

    title = ""

    if soup.title:
        title = soup.title.get_text(" ", strip=True)

    content = soup.get_text(
        separator="\n",
        strip=True
    )

    links = []

    for anchor in soup.find_all("a", href=True):

        href = anchor["href"].strip()

        if href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        links.append(href)

    return title, content, links


def crawl_website(start_url):
    """
    Crawl pages on the same hostname.
    Returns chunks and the canonical starting URL.
    """

    start_url = canonicalize_url(start_url)
    original_hostname = validate_url(start_url)

    # Validate the starting host before any requests
    validate_public_host(original_hostname)

    session = requests.Session()

    robots = get_robots_parser(start_url, session)

    queue = deque([(start_url, 0)])
    visited = set()
    documents = []

    while queue and len(visited) < MAX_PAGES:

        current_url, depth = queue.popleft()
        current_url = canonicalize_url(current_url)

        if current_url in visited:
            continue

        if not is_same_domain(current_url, original_hostname):
            continue

        if not robots.can_fetch(USER_AGENT, current_url):
            visited.add(current_url)
            continue

        if visited:
            time.sleep(REQUEST_DELAY)

        try:
            html, final_url = fetch_page(
                current_url,
                original_hostname,
                session
            )

            visited.add(current_url)

            if not html or not final_url:
                continue

            title, text, links = extract_page_content(html)

            if len(text.strip()) < 30:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": final_url,
                        "source_type": "website",
                        "title": title or final_url,
                        "page_url": final_url,
                        "hostname": original_hostname
                    }
                )
            )

            # Discover links only within configured crawl depth
            if depth < MAX_DEPTH:

                for link in links:

                    next_url = canonicalize_url(
                        urljoin(final_url, link)
                    )

                    if not is_same_domain(
                        next_url,
                        original_hostname
                    ):
                        continue

                    if next_url not in visited:
                        queue.append((next_url, depth + 1))

        except (
            requests.RequestException,
            ValueError
        ) as error:

            print(f"Website crawling error: {current_url}: {error}")
            visited.add(current_url)

    session.close()

    if not documents:
        raise ValueError(
            "No readable website content was found. "
            "Check the URL, robots.txt and website accessibility."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    return chunks, start_url, len(visited)
