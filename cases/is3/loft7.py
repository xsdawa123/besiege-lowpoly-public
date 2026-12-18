# Curved sides of a rounded rectangular to circular transition, looking along -Z
# bottom left, top left, top right, bottom right
back=[(-271,1616,2104),(-271,2060,2104),(275,2060,2104),(274,1616,2104)]
spine=[(-220,1647,2347),(-217,2016,2346),(218,2016,2346),(226,1647,2347)]
nose=[(-91,1705,2572),(-92,1888,2572),(92,1888,2572),(91,1705,2572)]
bm=[(-262,1823,2090),(0,2064,2100),(336,1823,2135),(0,1599,2106)]
nm=[(-133,1796,2571),(0,1929,2571),(133,1796,2571),(0,1666,2571)]
for i in range(4):
 j=(i+1)%4
 co('root',[back[i],back[j],nose[j],nose[i]],[bm[i],spine[j],nm[i],spine[i]],36,1,12)
