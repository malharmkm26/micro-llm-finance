import feedparser
feed_url = "https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL&region=US&lang=en-US"
feed = feedparser.parse(feed_url)
print("Status:", feed.get("status"))
print("Entries:", len(feed.entries))
print("Feed keys:", feed.keys())
print("Feed:", feed)
