import sqlite3


if __name__ == '__main__':

    conn = sqlite3.connect('lastfm_tags.db')
    conn.execute("ATTACH DATABASE 'mxm_dataset.db' AS other")

    print ('We get all bags of words for the words tagged with christmas')
    sql = "SELECT track_id, word, count FROM other.lyrics WHERE track_id IN (SELECT tids.tid FROM tid_tag, tids, tags WHERE tids.ROWID=tid_tag.tid AND tid_tag.tag=tags.ROWID AND tags.tag='christmas')"
    res = conn.execute(sql)
    data = res.fetchall()
    christmas_song_data = {}
    for track_id, word, count in data:
        if track_id not in christmas_song_data.keys():
            christmas_song_data[track_id] = [(word,count)]
        else:
            christmas_song_data[track_id].append((word,count))
    print(christmas_song_data.items())

    print ('We get all bags of words for the words NOT tagged with christmas')
    sql = "SELECT track_id, word, count FROM other.lyrics WHERE track_id NOT IN (SELECT tids.tid FROM tid_tag, tids, tags WHERE tids.ROWID=tid_tag.tid AND tid_tag.tag=tags.ROWID AND tags.tag='christmas')"
    res = conn.execute(sql)
    data = res.fetchall()
    other_song_data = {}
    for track_id, word, count in data:
        if track_id not in other_song_data.keys():
            other_song_data[track_id] = [(word,count)]
        else:
            other_song_data[track_id].append((word,count))
    print(other_song_data.items())

    # done, close connections
    conn.close()