import SoccerNet
from SoccerNet.Downloader import SoccerNetDownloader
mySoccerNetDownloader=SoccerNetDownloader(LocalDirectory="data/raw")
mySoccerNetDownloader.downloadDataTask(task="tracking-2023", split=["challenge"])