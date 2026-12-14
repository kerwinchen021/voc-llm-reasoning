from free2mc import to_mc, exposed
from fractions import Fraction
cases=[("s1","Tom has 12 apples and eats 5. How many are left?","7"),
       ("s2","A shirt costs 24.5 dollars. What do 2 shirts cost?","49"),
       ("s3","What is 3/4 of 10?","7.5"),("s4","How many legs do 0 cats have?","0"),
       ("s5","The temperature dropped from 3 to -4. What is the new temperature?","-4"),
       ("s6","Population was 1234. What is it?","1234")]
for q in cases:
    r=to_mc(*q); print(q[0], r and r["options"], r and r["answer"])
    if r:
        assert r["answer"] in r["options"] and len(set(r["options"]))==4
        assert to_mc(*q)==r  # deterministic
print("exposed same:", exposed(cases[0][1], [cases[0][1]]), "exposed other:", exposed(cases[0][1], [cases[1][1]]))
# answer position balance over many ids
from collections import Counter
pos=Counter(to_mc(f"id{i}","Q?",str(17+i))["options"].index(str(17+i)) for i in range(400)); print("answer position counts", dict(pos))
