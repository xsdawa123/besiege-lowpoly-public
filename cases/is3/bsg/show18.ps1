param($path,$src)
python view18.py $path $src
& "D:/steam/steam1/steamapps/common/Blender/blender.exe" -b --factory-startup --python-exit-code 1 -P "$path/render.py" -- "$w/bsg/$path" *> "$path/render.log"
Get-Content "$path/render.log" -Tail 4
