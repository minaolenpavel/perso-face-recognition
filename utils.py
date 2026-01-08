import os

def folder_length(folder:str) -> int:
    count = 0
    for f in os.scandir(folder):
        if f.is_file():
            count += 1
    return count