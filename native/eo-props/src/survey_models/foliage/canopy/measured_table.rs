// Written by scripts/vegetation/build-measured-leaves.py; do not edit.
// Source of the leaf area: USDA Urban Tree Database, RDS-2016-0005 (McPherson, van
// Doorn, Peper 2016). Blade lengths: sf-tree-species-v1.json and the script's LEAF_CM.
// Inputs (sha256):
//   373d8e3bd81decd9c4c84f60794953ba7db12a4ceb702fd78b842fc5873d6a12  native/eo-props/data/sf-tree-species-v1.json
//   482eff8c2fc29ba96029b22828cccb1576f5e65598e747340ed70ff61516cf72  native/eo-props/data/survey-models-v1.json.NOTICE.txt
//   0d349c457acda96ce75b3f79d9b6f23970003f36d62434e732b19d461795a0fa  public/data/sf/sf-tree-allometry.json
//   f8de05d781b775e91f1e1f50819132e7cfea290b13fd32b546bb9ba49684b5e0  public/data/sf/sf-tree-sizes.json.gz
//   ec5e01dc60fa826f18ca3b3f30aa79bf6e3481f038f30f1dc55cdab095efc663  TS3_Raw_tree_data.csv
//   85829e053d29a1ecdc272f7153d9309983a32c1cac3bc51accd022df28806b76  TS6_Growth_coefficients.csv
// Blade length sourced for 95 of 306 rows, 87.8 % of their trees; the rest use the kind's guess.
// Leaf area index from measured trees for 73 rows, else from curves.
// [species row, blade length mm (0: unknown), scale x1000, leaf area index x100]
#[rustfmt::skip]
pub(super) const TABLE: [[u16; 4]; 306] = [
    [0, 165, 1467, 258], // Platanus x hispanica. LAI: 92 measured trees of Platanus x acerifolia (InlEmp, InlVal, InterW, NoCalC, NoEast, SacVal, TpIntW); curve species NoCalC Platanus x acerifolia gave 2.62. Blade: species file
    [1, 95, 740, 225], // Tristaniopsis laurina. LAI: curve stand-in NoCalC Pittosporum undulatum; 0 measured trees near that trunk. Blade: species file
    [2, 75, 1086, 182], // Metrosideros excelsa. LAI: 16 measured trees of Metrosideros excelsa (SoCalC); curve species SoCalC Metrosideros excelsa gave 1.66. Blade: species file
    [3, 55, 919, 170], // Ficus microcarpa. LAI: 14 measured trees of Ficus thonningii (SoCalC); curve species SoCalC Ficus thonningii gave 1.48. Blade: species file
    [4, 135, 905, 131], // Lophostemon confertus. LAI: 18 measured trees of Tristaniopsis conferta (SoCalC); curve species SoCalC Tristaniopsis conferta gave 1.92. Blade: species file
    [5, 190, 958, 201], // Magnolia grandiflora. LAI: 90 measured trees of Magnolia grandiflora (CenFla, GulfCo, InlEmp, InlVal, NoCalC, Piedmt, SacVal, SoCalC); curve species NoCalC Magnolia grandiflora gave 2.32. Blade: species file
    [6, 125, 1003, 266], // Pittosporum undulatum. LAI: 24 measured trees of Pittosporum undulatum (NoCalC, SoCalC); curve species NoCalC Pittosporum undulatum gave 2.69. Blade: species file
    [7, 60, 763, 186], // Prunus cerasifera. LAI: 46 measured trees of Prunus cerasifera (InlVal, InterW, NoCalC, PacfNW); curve species NoCalC Prunus cerasifera gave 2.40. Blade: species file
    [8, 115, 1036, 120], // Prunus serrulata. LAI: 11 measured trees of Prunus serrulata (NoEast, PacfNW); curve species PacfNW Prunus serrulata gave 1.14. Blade: species file
    [9, 0, 921, 362], // Arbutus 'Marina'. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [10, 55, 734, 186], // Olea europaea. LAI: 13 measured trees of Olea europaea (SWDsrt); curve species SWDsrt Olea europaea gave 2.34. Blade: species file
    [11, 100, 1311, 394], // Acacia melanoxylon. LAI: curve species NoCalC Acacia melanoxylon; 5 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Acacia_melanoxylon
    [12, 60, 973, 186], // Pyrus calleryana. LAI: 74 measured trees of Pyrus calleryana (GulfCo, InlEmp, InterW, NoCalC, NoEast, Piedmt, TpIntW); curve species NoCalC Pyrus calleryana gave 3.19. Blade: species file
    [13, 38, 1004, 361], // Maytenus boaria. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Maytenus_boaria
    [14, 50, 780, 156], // Callistemon citrinus. LAI: 24 measured trees of Callistemon citrinus (SoCalC); curve species SoCalC Callistemon citrinus gave 1.96. Blade: https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name=Callistemon~citrinus
    [15, 65, 847, 194], // Ginkgo biloba. LAI: 46 measured trees of Ginkgo biloba (InlEmp, InlVal, MidWst, NoCalC, NoEast, SacVal); curve species NoCalC Ginkgo biloba gave 4.25. Blade: species file
    [17, 75, 1135, 253], // Corymbia ficifolia. LAI: 18 measured trees of Eucalyptus ficifolia (SoCalC); curve species SoCalC Eucalyptus ficifolia gave 2.51. Blade: species file
    [18, 45, 1586, 207], // Ulmus parvifolia. LAI: 49 measured trees of Ulmus parvifolia (CenFla, NoCalC, SWDsrt, SacVal); curve species NoCalC Ulmus parvifolia gave 2.50. Blade: species file
    [19, 0, 803, 209], // Eriobotrya deflexa. LAI: curve genus CenFla Eriobotrya japonica; 0 measured trees near that trunk. Blade: unknown
    [20, 0, 2321, 343], // Cupressus macrocarpa. LAI: curve stand-in NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [21, 125, 1150, 348], // Ligustrum lucidum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: species file
    [22, 115, 1846, 469], // Pinus radiata. LAI: 8 measured trees of Pinus radiata (NoCalC); curve species NoCalC Pinus radiata gave 4.08. Blade: https://en.wikipedia.org/wiki/Pinus_radiata
    [24, 0, 727, 154], // Juniperus chinensis. LAI: curve genus Piedmt Juniperus virginiana; 0 measured trees near that trunk. Blade: unknown
    [25, 65, 881, 248], // Pittosporum crassifolium. LAI: curve genus NoCalC Pittosporum undulatum; 0 measured trees near that trunk. Blade: species file
    [26, 0, 865, 287], // Pyrus kawakamii. LAI: curve species NoCalC Pyrus kawakamii; 6 measured trees near that trunk. Blade: unknown
    [27, 55, 832, 359], // Laurus nobilis. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: species file
    [28, 115, 1095, 377], // Liquidambar styraciflua. LAI: 108 measured trees of Liquidambar styraciflua (CenFla, GulfCo, InlEmp, InlVal, NoCalC, NoEast, PacfNW, Piedmt, SacVal, SoCalC, TpIntW); curve species NoCalC Liquidambar styraciflua gave 4.48. Blade: species file
    [29, 88, 715, 253], // Melaleuca quinquenervia. LAI: 28 measured trees of Melaleuca quinquenervia (SoCalC, Tropic); curve species SoCalC Melaleuca quinquenervia gave 3.38. Blade: https://en.wikipedia.org/wiki/Melaleuca_quinquenervia
    [30, 65, 832, 359], // Lagunaria patersonia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name=Lagunaria~patersonia
    [31, 115, 962, 813], // Agonis flexuosa. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: species file
    [32, 110, 1395, 328], // Myoporum laetum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: species file
    [33, 10, 839, 203], // Jacaranda mimosifolia. LAI: 19 measured trees of Jacaranda mimosifolia (InlEmp, SoCalC); curve species SoCalC Jacaranda mimosifolia gave 2.66. Blade: https://en.wikipedia.org/wiki/Jacaranda_mimosifolia
    [34, 75, 696, 538], // Afrocarpus gracilior. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: species file
    [35, 90, 811, 84], // Acer rubrum. LAI: 48 measured trees of Acer rubrum (CenFla, GulfCo, LoMidW, MidWst, NoEast, PacfNW, Piedmt); curve species PacfNW Acer rubrum gave 4.46. Blade: species file
    [38, 80, 1935, 445], // Eucalyptus polyanthemos. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Eucalyptus_polyanthemos
    [39, 45, 1012, 225], // Schinus terebinthifolius. LAI: 34 measured trees of Schinus terebinthifolius (InlEmp, SoCalC); curve species SoCalC Schinus terebinthifolius gave 2.34. Blade: https://en.wikipedia.org/wiki/Schinus_terebinthifolia
    [40, 90, 660, 192], // Callistemon viminalis. LAI: curve genus SoCalC Callistemon citrinus; 0 measured trees near that trunk. Blade: species file
    [42, 75, 580, 274], // Acer buergerianum. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: species file
    [44, 0, 921, 362], // Lyonothamnus floribundus. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [45, 50, 889, 197], // Ceratonia siliqua. LAI: 8 measured trees of Ceratonia siliqua (SoCalC); curve species SoCalC Ceratonia siliqua gave 2.07. Blade: https://landscapeplants.oregonstate.edu/plants/ceratonia-siliqua
    [46, 45, 869, 179], // Quercus agrifolia. LAI: 19 measured trees of Quercus agrifolia (InlEmp, NoCalC, SacVal); curve species NoCalC Quercus agrifolia gave 2.81. Blade: species file
    [47, 75, 698, 237], // Crataegus phaenopyrum. LAI: curve genus PacfNW Crataegus x lavallei; 0 measured trees near that trunk. Blade: species file
    [48, 14, 542, 983], // Leptospermum scoparium. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Leptospermum_scoparium
    [49, 150, 1743, 348], // Eucalyptus sideroxylon. LAI: 18 measured trees of Eucalyptus sideroxylon (InlEmp); curve species InlEmp Eucalyptus sideroxylon gave 1.99. Blade: species file
    [50, 75, 1004, 361], // Arbutus unedo. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Arbutus_unedo
    [51, 75, 742, 195], // Pistacia chinensis. LAI: 64 measured trees of Pistacia chinensis (InlEmp, InlVal, InterW, NoCalC, SWDsrt, SacVal); curve species NoCalC Pistacia chinensis gave 3.22. Blade: https://landscapeplants.oregonstate.edu/plants/pistacia-chinensis
    [52, 60, 715, 963], // Syzygium paniculatum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Syzygium_paniculatum
    [53, 80, 669, 352], // Acer palmatum. LAI: 8 measured trees of Acer palmatum (NoCalC); curve species NoCalC Acer palmatum gave 2.89. Blade: https://en.wikipedia.org/wiki/Acer_palmatum
    [54, 225, 2481, 253], // Eucalyptus globulus. LAI: 8 measured trees of Eucalyptus globulus (NoCalC); curve species NoCalC Eucalyptus globulus gave 3.82. Blade: https://en.wikipedia.org/wiki/Eucalyptus_globulus
    [55, 108, 1150, 348], // Geijera parviflora. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Geijera_parviflora
    [57, 6, 891, 529], // Acacia baileyana. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Acacia_baileyana
    [59, 0, 1866, 434], // Fraxinus uhdei. LAI: 24 measured trees of Fraxinus uhdei (InlEmp, SWDsrt); curve species InlEmp Fraxinus uhdei gave 2.61. Blade: unknown
    [61, 40, 732, 344], // Rhamnus alaternus. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Rhamnus_alaternus
    [62, 25, 1004, 314], // Taxus baccata. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Taxus_baccata
    [63, 40, 698, 237], // Crataegus laevigata. LAI: curve genus PacfNW Crataegus x lavallei; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Crataegus_laevigata
    [64, 150, 1372, 468], // Pinus pinea. LAI: curve genus NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Stone_pine
    [65, 250, 936, 683], // Pinus canariensis. LAI: 15 measured trees of Pinus canariensis (InlEmp, SoCalC); curve species SoCalC Pinus canariensis gave 4.94. Blade: https://en.wikipedia.org/wiki/Pinus_canariensis
    [67, 22, 768, 932], // Leptospermum laevigatum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Leptospermum_laevigatum
    [68, 20, 1229, 507], // Sequoia sempervirens. LAI: 16 measured trees of Sequoia sempervirens (NoCalC, SacVal); curve species NoCalC Sequoia sempervirens gave 8.76. Blade: https://en.wikipedia.org/wiki/Sequoia_sempervirens
    [71, 30, 944, 259], // Pittosporum tenuifolium. LAI: curve genus NoCalC Pittosporum undulatum; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Pittosporum_tenuifolium
    [72, 135, 1720, 277], // Ulmus americana. LAI: 37 measured trees of Ulmus americana (MidWst, NMtnPr, NoCalC, NoEast, PacfNW); curve species NoCalC Ulmus americana gave 2.73. Blade: https://en.wikipedia.org/wiki/Ulmus_americana
    [73, 65, 1653, 713], // Populus nigra. LAI: curve genus PacfNW Populus balsamifera subsp. trichocarpa; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Populus_nigra
    [74, 0, 1192, 389], // Schinus molle. LAI: curve species InlEmp Schinus molle; 7 measured trees near that trunk. Blade: unknown
    [75, 114, 832, 359], // Photinia fraseri. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://plants.ces.ncsu.edu/plants/photinia-x-fraseri/
    [76, 50, 1743, 337], // Ulmus pumila. LAI: 86 measured trees of Ulmus pumila (InterW, LoMidW, MidWst, NMtnPr, TpIntW); curve species InterW Ulmus pumila gave 3.97. Blade: https://en.wikipedia.org/wiki/Ulmus_pumila
    [77, 105, 763, 240], // Prunus x yedoensis. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Prunus_%C3%97_yedoensis
    [78, 31, 962, 314], // Melaleuca linariifolia. LAI: curve genus SoCalC Melaleuca quinquenervia; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Melaleuca_linariifolia
    [79, 55, 1051, 54], // Koelreuteria paniculata. LAI: 20 measured trees of Koelreuteria paniculata (InlVal, InterW); curve species InlVal Koelreuteria paniculata gave 2.00. Blade: https://en.wikipedia.org/wiki/Koelreuteria_paniculata
    [81, 175, 1255, 218], // Platanus racemosa. LAI: curve species InlEmp Platanus racemosa; 5 measured trees near that trunk. Blade: https://landscapeplants.oregonstate.edu/plants/platanus-racemosa
    [82, 51, 1004, 217], // Zelkova serrata. LAI: 18 measured trees of Zelkova serrata (InlVal, NoEast, SacVal); curve species InlVal Zelkova serrata gave 2.05. Blade: https://plants.ces.ncsu.edu/plants/zelkova-serrata/
    [84, 90, 696, 214], // Podocarpus macrophyllus. LAI: 16 measured trees of Podocarpus macrophyllus (SoCalC); curve species SoCalC Podocarpus macrophyllus gave 2.69. Blade: https://en.wikipedia.org/wiki/Podocarpus_macrophyllus
    [85, 138, 1068, 397], // Liriodendron tulipifera. LAI: 30 measured trees of Liriodendron tulipifera (InlEmp, NoCalC, SacVal); curve species NoCalC Liriodendron tulipifera gave 3.77. Blade: https://en.wikipedia.org/wiki/Liriodendron_tulipifera
    [86, 165, 1653, 428], // Corymbia citriodora. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Corymbia_citriodora
    [87, 38, 1028, 398], // Robinia x ambigua. LAI: curve genus NoCalC Robinia pseudoacacia; 0 measured trees near that trunk. Blade: https://landscapeplants.oregonstate.edu/plants/robinia-pseudoacacia
    [88, 114, 883, 264], // Prunus domestica. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: https://plants.ces.ncsu.edu/plants/prunus-domestica/
    [89, 275, 813, 559], // Acacia stenophylla. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Acacia_stenophylla
    [90, 118, 842, 137], // Cupaniopsis anacardioides. LAI: curve species SoCalC Cupaniopsis anacardioides; 7 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Cupaniopsis_anacardioides
    [92, 90, 601, 201], // Cercis canadensis. LAI: curve species LoMidW Cercis canadensis; 3 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Cercis_canadensis
    [93, 114, 1082, 154], // Celtis sinensis. LAI: 11 measured trees of Celtis sinensis (InlVal, SacVal); curve species InlVal Celtis sinensis gave 3.39. Blade: https://plants.ces.ncsu.edu/plants/celtis-sinensis/
    [94, 62, 869, 281], // Quercus suber. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Quercus_suber
    [96, 0, 692, 225], // Prunus blireiana. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [97, 115, 785, 214], // Magnolia doltsopa. LAI: curve genus NoCalC Magnolia grandiflora; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Magnolia_doltsopa
    [98, 175, 723, 164], // Eriobotrya japonica. LAI: 12 measured trees of Eriobotrya japonica (CenFla); curve species CenFla Eriobotrya japonica gave 2.02. Blade: https://en.wikipedia.org/wiki/Loquat
    [99, 60, 922, 457], // Quercus ilex. LAI: 10 measured trees of Quercus ilex (InlEmp); curve species InlVal Quercus ilex gave 2.17. Blade: https://en.wikipedia.org/wiki/Quercus_ilex
    [100, 65, 865, 716], // Carpinus betulus. LAI: curve genus PacfNW Carpinus betulus 'Fastigiata'; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Carpinus_betulus
    [101, 75, 921, 362], // Ligustrum japonicum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Ligustrum_japonicum
    [102, 114, 580, 274], // Acer x freemanii. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: https://plants.ces.ncsu.edu/plants/acer-x-freemanii/
    [103, 115, 783, 310], // x Chitalpa tashkentensis. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Chitalpa
    [104, 65, 1484, 243], // Quercus tomentella. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Quercus_tomentella
    [105, 0, 640, 345], // Cupressus sempervirens. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [106, 0, 640, 345], // Thuja occidentalis. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [108, 100, 1003, 269], // Pittosporum eugenioides. LAI: curve genus NoCalC Pittosporum undulatum; 0 measured trees near that trunk. Blade: https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name=Pittosporum~eugenioides
    [109, 120, 921, 362], // Hymenosporum flavum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name=Hymenosporum~flavum
    [110, 50, 997, 324], // Betula pendula. LAI: 17 measured trees of Betula pendula (InlVal, PacfNW); curve species PacfNW Betula pendula gave 4.17. Blade: https://en.wikipedia.org/wiki/Betula_pendula
    [111, 55, 701, 265], // Tilia cordata. LAI: 25 measured trees of Tilia cordata (LoMidW, MidWst, NMtnPr, NoEast, PacfNW); curve species PacfNW Tilia cordata gave 5.20. Blade: https://en.wikipedia.org/wiki/Tilia_cordata
    [112, 75, 979, 194], // Koelreuteria bipinnata. LAI: curve genus InlVal Koelreuteria paniculata; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Koelreuteria_bipinnata
    [113, 115, 922, 270], // Aesculus californica. LAI: curve genus NoEast Aesculus hippocastanum; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Aesculus_californica
    [114, 38, 1403, 350], // Cedrus deodara. LAI: 18 measured trees of Cedrus deodara (SacVal, SoCalC); curve species SoCalC Cedrus deodara gave 3.14. Blade: https://en.wikipedia.org/wiki/Cedrus_deodara
    [115, 62, 794, 260], // Malus floribunda. LAI: curve genus PacfNW Malus angustifolia; 0 measured trees near that trunk. Blade: https://landscapeplants.oregonstate.edu/plants/malus-floribunda
    [116, 0, 985, 284], // Aesculus x carnea. LAI: curve genus NoEast Aesculus hippocastanum; 0 measured trees near that trunk. Blade: unknown
    [117, 55, 897, 54], // Fraxinus angustifolia. LAI: 13 measured trees of Fraxinus angustifolia (InterW); curve species InterW Fraxinus angustifolia gave 0.42. Blade: https://en.wikipedia.org/wiki/Fraxinus_angustifolia
    [118, 12, 715, 338], // Melaleuca ericifolia. LAI: curve genus SoCalC Melaleuca quinquenervia; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Melaleuca_ericifolia
    [119, 114, 880, 261], // Cinnamomum camphora. LAI: 47 measured trees of Cinnamomum camphora (CenFla, InlEmp, InlVal, NoCalC, SacVal, SoCalC); curve species NoCalC Cinnamomum camphora gave 2.90. Blade: https://plants.ces.ncsu.edu/plants/cinnamomum-camphora/
    [120, 60, 660, 993], // Syzygium australe. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Syzygium_australe
    [121, 0, 875, 223], // Magnolia champaca. LAI: curve genus NoCalC Magnolia grandiflora; 0 measured trees near that trunk. Blade: unknown
    [123, 0, 1173, 206], // Cassia leptophylla. LAI: curve genus Tropic Cassia x nealiae; 0 measured trees near that trunk. Blade: unknown
    [124, 0, 814, 237], // Pittosporum tobira. LAI: curve genus NoCalC Pittosporum undulatum; 0 measured trees near that trunk. Blade: unknown
    [125, 51, 635, 167], // Lagerstroemia indica. LAI: 43 measured trees of Lagerstroemia indica (CenFla, GulfCo, InlEmp, InlVal, SacVal); curve species InlVal Lagerstroemia indica gave 2.22. Blade: https://plants.ces.ncsu.edu/plants/lagerstroemia-indica/
    [128, 100, 2154, 417], // Eucalyptus nicholii. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Eucalyptus_nicholii
    [129, 0, 1495, 455], // Cupressus x leylandii. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [130, 0, 732, 344], // Ceiba speciosa. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [132, 70, 694, 213], // Cercis occidentalis. LAI: curve genus LoMidW Cercis canadensis; 0 measured trees near that trunk. Blade: https://en.wikipedia.org/wiki/Cercis_occidentalis
    [133, 0, 849, 449], // Pinus thunbergii. LAI: curve genus NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [134, 0, 916, 317], // Melaleuca styphelioides. LAI: curve genus SoCalC Melaleuca quinquenervia; 0 measured trees near that trunk. Blade: unknown
    [136, 0, 1132, 659], // Corymbia maculata. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [137, 0, 958, 232], // Magnolia x soulangeana. LAI: curve genus NoCalC Magnolia grandiflora; 0 measured trees near that trunk. Blade: unknown
    [138, 0, 1160, 295], // Acer saccharinum. LAI: 30 measured trees of Acer saccharinum (InlVal, LoMidW, MidWst, NMtnPr, NoEast, Piedmt, TpIntW); curve species InlVal Acer saccharinum gave 3.11. Blade: unknown
    [140, 0, 1003, 77], // Gleditsia triacanthos. LAI: 66 measured trees of Gleditsia triacanthos (GulfCo, InlVal, InterW, LoMidW, MidWst, NMtnPr, NoEast, TpIntW); curve species InlVal Gleditsia triacanthos gave 1.84. Blade: unknown
    [141, 0, 921, 362], // Heteromeles arbutifolia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [142, 0, 1150, 348], // Persea americana. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [143, 0, 2224, 409], // Eucalyptus camaldulensis. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [145, 0, 621, 325], // Elaeocarpus decipiens. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [146, 0, 603, 356], // Melaleuca nesophila. LAI: curve genus SoCalC Melaleuca quinquenervia; 0 measured trees near that trunk. Blade: unknown
    [147, 0, 1246, 530], // Morus alba. LAI: curve species PacfNW Morus alba; 7 measured trees near that trunk. Blade: unknown
    [148, 0, 1179, 430], // Acacia longifolia. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [150, 0, 921, 362], // Hakea suaveolens. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [151, 0, 674, 168], // Quercus virginiana. LAI: 28 measured trees of Quercus virginiana (CenFla, GulfCo, SWDsrt); curve species SWDsrt Quercus virginiana gave 2.47. Blade: unknown
    [153, 0, 1458, 333], // Grevillea robusta. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [154, 0, 1403, 314], // Cedrus atlantica. LAI: curve genus SoCalC Cedrus deodara; 0 measured trees near that trunk. Blade: unknown
    [155, 0, 569, 145], // Ilex aquifolium. LAI: curve genus Tropic Ilex paraguariensis; 0 measured trees near that trunk. Blade: unknown
    [156, 0, 1116, 482], // Araucaria heterophylla. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [158, 0, 739, 146], // Ilex altaclarensis. LAI: curve genus Tropic Ilex paraguariensis; 0 measured trees near that trunk. Blade: unknown
    [159, 0, 761, 1063], // Calocedrus decurrens. LAI: 11 measured trees of Calocedrus decurrens (PacfNW); curve species PacfNW Calocedrus decurrens gave 9.61. Blade: unknown
    [160, 0, 813, 259], // Casuarina cunninghamiana. LAI: curve genus Tropic Casuarina equisetifolia; 0 measured trees near that trunk. Blade: unknown
    [162, 0, 692, 225], // Prunus persica. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [163, 0, 1584, 318], // Fraxinus americana. LAI: 76 measured trees of Fraxinus americana (InterW, LoMidW, MidWst, NMtnPr, TpIntW); curve species InterW Fraxinus americana gave 1.90. Blade: unknown
    [164, 0, 783, 351], // Tibouchina urvilleana. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [165, 0, 681, 152], // Ficus carica. LAI: curve genus SoCalC Ficus thonningii; 0 measured trees near that trunk. Blade: unknown
    [166, 0, 1294, 548], // Eucalyptus leucoxylon. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [167, 0, 856, 259], // Prunus lyonii. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [170, 0, 1307, 278], // Tilia tomentosa. LAI: 9 measured trees of Tilia tomentosa (NoEast); curve species NoEast Tilia tomentosa gave 3.57. Blade: unknown
    [171, 0, 1004, 361], // Albizia julibrissin. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [172, 0, 883, 264], // Prunus subhirtella. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [173, 0, 1277, 337], // Alnus rhombifolia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [174, 0, 950, 471], // Araucaria columnaris. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [176, 0, 1066, 301], // Prunus laurocerasus. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [177, 0, 921, 362], // Azara microphylla. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [180, 0, 621, 325], // Cotinus coggygria. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [182, 0, 612, 218], // Prunus caroliniana. LAI: 9 measured trees of Prunus caroliniana (CenFla, SoCalC); curve species SoCalC Prunus caroliniana gave 2.56. Blade: unknown
    [183, 0, 1181, 704], // Acer macrophyllum. LAI: curve species PacfNW Acer macrophyllum; 1 measured trees near that trunk. Blade: unknown
    [185, 0, 1150, 348], // Nerium oleander. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [186, 0, 1215, 342], // Styphnolobium japonicum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [187, 0, 977, 151], // Ficus rubiginosa. LAI: curve genus SoCalC Ficus thonningii; 0 measured trees near that trunk. Blade: unknown
    [188, 0, 921, 362], // Quillaja saponaria. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [192, 0, 832, 359], // Nyssa sylvatica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [193, 0, 1048, 448], // Liquidambar orientalis. LAI: curve genus NoCalC Liquidambar styraciflua; 0 measured trees near that trunk. Blade: unknown
    [195, 0, 692, 225], // Prunus armeniaca. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [196, 0, 1800, 764], // Pseudotsuga menziesii. LAI: curve species PacfNW Pseudotsuga menziesii; 6 measured trees near that trunk. Blade: unknown
    [197, 0, 891, 529], // Acacia cognata. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [198, 0, 839, 614], // Eucalyptus lehmannii. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [199, 0, 1434, 523], // Eucalyptus viminalis. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [200, 0, 1279, 402], // Acacia decurrens. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [203, 0, 1081, 353], // Umbellularia californica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [204, 0, 1777, 468], // Eucalyptus robusta. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [205, 0, 902, 183], // Rhus lancea. LAI: 10 measured trees of Rhus lancea (SWDsrt); curve species SWDsrt Rhus lancea gave 2.38. Blade: unknown
    [207, 0, 1375, 263], // Robinia pseudoacacia. LAI: 11 measured trees of Robinia pseudoacacia (NoCalC, TpIntW); curve species NoCalC Robinia pseudoacacia gave 4.07. Blade: unknown
    [208, 0, 1150, 348], // Alnus cordata. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [210, 0, 411, 393], // Quercus douglasii. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: unknown
    [212, 0, 1523, 508], // Eucalyptus pulverulenta. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [213, 0, 1133, 299], // Pinus halepensis. LAI: 12 measured trees of Pinus halepensis (SWDsrt); curve species SWDsrt Pinus halepensis gave 3.68. Blade: unknown
    [214, 0, 917, 465], // Pinus muricata. LAI: curve genus NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [215, 0, 732, 344], // Banksia integrifolia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [216, 0, 1100, 262], // Brachychiton acerifolius. LAI: curve genus InlEmp Brachychiton populneum; 0 measured trees near that trunk. Blade: unknown
    [218, 0, 692, 225], // Prunus ilicifolia. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [221, 0, 917, 465], // Metasequoia glyptostroboides. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [223, 0, 1354, 368], // Acer japonicum. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: unknown
    [224, 0, 668, 140], // Brachychiton populneus. LAI: curve genus InlEmp Brachychiton populneum; 0 measured trees near that trunk. Blade: unknown
    [225, 0, 621, 325], // Chionanthus retusus. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [226, 0, 1316, 221], // Quercus rubra. LAI: 56 measured trees of Quercus rubra (LoMidW, MidWst, NoEast, PacfNW, Piedmt, SacVal, TpIntW); curve species PacfNW Quercus rubra gave 2.87. Blade: unknown
    [227, 0, 1081, 353], // Salix matsudana. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [229, 0, 1133, 217], // Celtis occidentalis. LAI: 35 measured trees of Celtis occidentalis (LoMidW, MidWst, NMtnPr, SacVal); curve species SacVal Celtis occidentalis gave 1.84. Blade: unknown
    [230, 0, 2430, 523], // Fagus sylvatica. LAI: 19 measured trees of Fagus sylvatica (PacfNW); curve species PacfNW Fagus sylvatica gave 5.82. Blade: unknown
    [231, 0, 732, 344], // Ligustrum ovalifolium. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [232, 0, 1246, 339], // Persea indica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [233, 0, 1192, 543], // Populus tremuloides. LAI: curve genus PacfNW Populus balsamifera subsp. trichocarpa; 0 measured trees near that trunk. Blade: unknown
    [235, 0, 1335, 332], // Salix lasiolepis. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [241, 0, 497, 204], // Araucaria araucana. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [243, 0, 1860, 242], // Quercus robur. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: unknown
    [244, 0, 647, 319], // Quercus wislizenii. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: unknown
    [245, 0, 967, 501], // Acacia cyclops. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [246, 0, 1004, 361], // Albizia distachya. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [247, 0, 1172, 654], // Corymbia calophylla. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [248, 0, 849, 449], // Cryptomeria japonica. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [250, 0, 693, 310], // Quercus engelmannii. LAI: curve genus NoCalC Quercus agrifolia; 0 measured trees near that trunk. Blade: unknown
    [251, 0, 1277, 337], // Salix babylonica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [252, 0, 1241, 393], // Tilia americana. LAI: 41 measured trees of Tilia americana (MidWst, NMtnPr, PacfNW, TpIntW); curve species PacfNW Tilia americana gave 7.42. Blade: unknown
    [253, 0, 547, 63], // Cornus florida. LAI: curve species Piedmt Cornus florida; 6 measured trees near that trunk. Blade: unknown
    [254, 0, 1935, 445], // Eucalyptus rudis. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [255, 0, 2327, 358], // Fraxinus ornus. LAI: curve genus NoCalC Fraxinus velutina; 0 measured trees near that trunk. Blade: unknown
    [256, 0, 732, 344], // Psidium guajava. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [258, 0, 1209, 219], // Acer negundo. LAI: 13 measured trees of Acer negundo (MidWst); curve species MidWst Acer negundo gave 2.37. Blade: unknown
    [260, 0, 1502, 305], // Juglans regia. LAI: curve genus TpIntW Juglans nigra; 0 measured trees near that trunk. Blade: unknown
    [261, 0, 338, 34], // Juniperus californica. LAI: curve genus Piedmt Juniperus virginiana; 0 measured trees near that trunk. Blade: unknown
    [262, 0, 1004, 361], // Leucodendron argenteum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [263, 0, 732, 344], // Citrus aurantifolia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [264, 0, 2221, 332], // Juglans nigra. LAI: 44 measured trees of Juglans nigra (LoMidW, TpIntW); curve species TpIntW Juglans nigra gave 3.23. Blade: unknown
    [265, 0, 1450, 254], // Quercus lobata. LAI: 12 measured trees of Quercus lobata (SacVal); curve species SacVal Quercus lobata gave 3.31. Blade: unknown
    [266, 0, 732, 344], // Ailanthus altissima. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [267, 0, 621, 325], // Arctostaphylos manzanita. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [268, 0, 866, 357], // Celtis australis. LAI: curve genus InlVal Celtis sinensis; 0 measured trees near that trunk. Blade: unknown
    [270, 0, 779, 62], // Quercus palustris. LAI: 18 measured trees of Quercus palustris (MidWst, NoEast); curve species MidWst Quercus palustris gave 0.66. Blade: unknown
    [271, 0, 580, 274], // Acer circinatum. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: unknown
    [272, 0, 1236, 327], // Aesculus hippocastanum. LAI: 8 measured trees of Aesculus hippocastanum (NoEast); curve species NoEast Aesculus hippocastanum gave 3.58. Blade: unknown
    [273, 0, 719, 79], // Betula nigra. LAI: curve species Piedmt Betula nigra; 6 measured trees near that trunk. Blade: unknown
    [274, 0, 2356, 395], // Eucalyptus cinerea. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [275, 0, 453, 171], // Magnolia x alba. LAI: curve genus NoCalC Magnolia grandiflora; 0 measured trees near that trunk. Blade: unknown
    [276, 0, 1081, 353], // Myrica californica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [278, 0, 1585, 689], // Populus alba. LAI: curve genus PacfNW Populus balsamifera subsp. trichocarpa; 0 measured trees near that trunk. Blade: unknown
    [279, 0, 2221, 356], // Sequoiadendron giganteum. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [280, 0, 921, 362], // Solanum rantonnetii. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [282, 0, 1309, 474], // Thuja plicata. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [284, 0, 1366, 327], // Allocasuarina verticillata. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [287, 0, 603, 265], // Podocarpus henkelii. LAI: curve genus SoCalC Podocarpus macrophyllus; 0 measured trees near that trunk. Blade: unknown
    [288, 0, 1812, 768], // Populus trichocarpa. LAI: curve genus PacfNW Populus balsamifera subsp. trichocarpa; 0 measured trees near that trunk. Blade: unknown
    [289, 0, 832, 359], // Punica granatum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [291, 0, 1150, 348], // Viburnum odoratissimum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [292, 0, 497, 301], // Abutilon hybridum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [293, 0, 715, 963], // Acca sellowiana. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [294, 0, 640, 345], // Chamaecyparis lawsoniana. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [295, 0, 1636, 286], // Chiranthodendron pentadactylon. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [297, 0, 2291, 402], // Eucalyptus saligna. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [299, 0, 1603, 282], // Persea borbonia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [300, 0, 982, 284], // Prunus lusitanica. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [302, 0, 1116, 351], // Salix discolor. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [303, 0, 732, 222], // Triadica sebifera. LAI: 8 measured trees of Triadica sebifera (CenFla); curve species CenFla Triadica sebifera gave 2.20. Blade: unknown
    [304, 0, 1465, 357], // Acacia dealbata. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [308, 0, 917, 465], // Chamaecyparis obtusa. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [310, 0, 732, 344], // Diospyros kaki. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [311, 0, 1928, 480], // Ficus macrophylla. LAI: curve genus SoCalC Ficus thonningii; 0 measured trees near that trunk. Blade: unknown
    [312, 0, 963, 362], // Hakea laurina. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [313, 0, 1155, 268], // Juniperus silicicola. LAI: curve genus Piedmt Juniperus virginiana; 0 measured trees near that trunk. Blade: unknown
    [315, 0, 1090, 355], // Quercus alba. LAI: curve species Piedmt Quercus alba; 6 measured trees near that trunk. Blade: unknown
    [317, 0, 1287, 240], // Schinus polygamus. LAI: curve genus SoCalC Schinus terebinthifolius; 0 measured trees near that trunk. Blade: unknown
    [318, 0, 1179, 430], // Acacia vestita. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [320, 0, 497, 301], // Cedrela fissilis. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [322, 0, 641, 77], // Cornus nuttallii. LAI: curve genus Piedmt Cornus florida; 0 measured trees near that trunk. Blade: unknown
    [325, 0, 2600, 372], // Eucalyptus gunnii. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [327, 0, 679, 334], // Fortunella margarita. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [328, 0, 668, 44], // Fraxinus velutina. LAI: 26 measured trees of Fraxinus velutina (InterW, NoCalC, SWDsrt); curve species NoCalC Fraxinus velutina gave 3.25. Blade: unknown
    [329, 0, 2937, 276], // Juglans hindsii. LAI: curve genus TpIntW Juglans nigra; 0 measured trees near that trunk. Blade: unknown
    [330, 0, 542, 983], // Leptospermum petersonii. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [331, 0, 795, 435], // Liquidambar formosana. LAI: curve genus NoCalC Liquidambar styraciflua; 0 measured trees near that trunk. Blade: unknown
    [332, 0, 1335, 332], // Melia azedarach. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [333, 0, 1811, 306], // Paulownia fortunei. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [335, 0, 1309, 474], // Pinus coulteri. LAI: curve genus NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [336, 0, 1714, 346], // Platanus occidentalis. LAI: 32 measured trees of Platanus occidentalis (CenFla, GulfCo, TpIntW); curve species TpIntW Platanus occidentalis gave 3.77. Blade: unknown
    [340, 0, 1603, 277], // Sambucus nigra. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [341, 0, 1116, 516], // Taxodium mucronatum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [343, 0, 621, 325], // Ziziphus jujuba. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [344, 0, 731, 590], // Acacia iteaphylla. LAI: curve genus NoCalC Acacia melanoxylon; 0 measured trees near that trunk. Blade: unknown
    [345, 0, 694, 269], // Acer platanoides. LAI: 30 measured trees of Acer platanoides (LoMidW, MidWst, NMtnPr, NoEast, PacfNW, TpIntW); curve species PacfNW Acer platanoides gave 5.68. Blade: unknown
    [348, 0, 497, 301], // Citrus x meyeri. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [349, 0, 832, 359], // Corylus colurna. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [350, 0, 832, 359], // Corynocarpus laevigata. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [351, 0, 1971, 288], // Erythrina caffra. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [352, 0, 2324, 398], // Eucalyptus melliodora. LAI: curve genus NoCalC Eucalyptus globulus; 0 measured trees near that trunk. Blade: unknown
    [354, 0, 1732, 304], // Griselinia lucida. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [357, 0, 476, 184], // Malus sylvestris. LAI: curve genus PacfNW Malus angustifolia; 0 measured trees near that trunk. Blade: unknown
    [360, 0, 621, 325], // Paulownia tomentosa. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [361, 0, 1433, 448], // Pinus contorta. LAI: 30 measured trees of Pinus contorta (PacfNW); curve genus NoCalC Pinus radiata gave 4.62. Blade: unknown
    [362, 0, 510, 185], // Prunus campanulata. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [366, 0, 1668, 292], // Radermachera sinica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [367, 0, 537, 208], // Rhus typhina. LAI: curve genus SWDsrt Rhus lancea; 0 measured trees near that trunk. Blade: unknown
    [368, 0, 1636, 286], // Styrax japonicus. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [370, 0, 1004, 361], // Xylosma congesta. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [371, 0, 382, 233], // Acer campestre. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: unknown
    [372, 0, 382, 233], // Acer paxii. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: unknown
    [373, 0, 1237, 357], // Acer pseudoplatanus. LAI: curve genus NoCalC Acer palmatum; 0 measured trees near that trunk. Blade: unknown
    [374, 0, 2992, 523], // Acer saccharum. LAI: 82 measured trees of Acer saccharum (LoMidW, MidWst, NMtnPr, NoEast, PacfNW, Piedmt, TpIntW); curve species PacfNW Acer saccharum gave 5.49. Blade: unknown
    [376, 0, 1150, 313], // Araucaria bidwillii. LAI: curve conifer NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [377, 0, 497, 301], // Arbutus menziesii. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [378, 0, 1593, 282], // Auranticarpa rhombifolia. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [379, 0, 1260, 329], // Brachychiton discolor. LAI: curve genus InlEmp Brachychiton populneum; 0 measured trees near that trunk. Blade: unknown
    [380, 0, 526, 90], // Brachychiton rupestris. LAI: curve genus InlEmp Brachychiton populneum; 0 measured trees near that trunk. Blade: unknown
    [383, 0, 832, 200], // Callistemon salignus. LAI: curve genus SoCalC Callistemon citrinus; 0 measured trees near that trunk. Blade: unknown
    [384, 0, 632, 9], // Carya illinoinensis. LAI: curve species GulfCo Carya illinoinensis; 0 measured trees near that trunk. Blade: unknown
    [385, 0, 468, 128], // Cassia excelsa. LAI: curve genus Tropic Cassia x nealiae; 0 measured trees near that trunk. Blade: unknown
    [386, 0, 794, 294], // Cedrus libani. LAI: curve genus SoCalC Cedrus deodara; 0 measured trees near that trunk. Blade: unknown
    [387, 0, 921, 362], // Cercidiphyllum japonicum. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [394, 0, 1081, 353], // Euphorbia ingens. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [397, 0, 578, 46], // Ilex opaca. LAI: 28 measured trees of Ilex opaca (GulfCo, Piedmt); curve species Piedmt Ilex opaca gave 0.74. Blade: unknown
    [398, 0, 717, 270], // Juglans californica. LAI: curve genus TpIntW Juglans nigra; 0 measured trees near that trunk. Blade: unknown
    [402, 0, 497, 301], // Macadamia tetraphylla. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [403, 0, 497, 301], // Mangifera indica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [404, 0, 1150, 123], // Melaleuca leucadendron. LAI: curve genus SoCalC Melaleuca quinquenervia; 0 measured trees near that trunk. Blade: unknown
    [405, 0, 347, 332], // Metrosideros robusta. LAI: curve genus SoCalC Metrosideros excelsa; 0 measured trees near that trunk. Blade: unknown
    [406, 0, 497, 301], // Moringa oleifera. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [407, 0, 1119, 539], // Morus rubra. LAI: curve genus PacfNW Morus alba; 0 measured trees near that trunk. Blade: unknown
    [411, 0, 737, 535], // Pinus strobus. LAI: 11 measured trees of Pinus strobus (LoMidW, NoEast); curve species LoMidW Pinus strobus gave 5.24. Blade: unknown
    [412, 0, 1353, 128], // Pinus sylvestris. LAI: 26 measured trees of Pinus sylvestris (InterW, TpIntW); curve species InterW Pinus sylvestris gave 1.38. Blade: unknown
    [413, 0, 1116, 482], // Pinus torreyana. LAI: curve genus NoCalC Pinus radiata; 0 measured trees near that trunk. Blade: unknown
    [414, 0, 2081, 491], // Populus deltoides. LAI: 15 measured trees of Populus deltoides (LoMidW); curve species LoMidW Populus deltoides gave 6.70. Blade: unknown
    [415, 0, 510, 185], // Prunus sargentii. LAI: curve genus NoCalC Prunus cerasifera; 0 measured trees near that trunk. Blade: unknown
    [418, 0, 497, 301], // Stenocarpus sinuatus. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [419, 0, 1277, 337], // Torreya californica. LAI: curve broadleaf median NoCalC; 0 measured trees near that trunk. Blade: unknown
    [420, 0, 1287, 245], // Ulmus procera. LAI: curve genus NoCalC Ulmus americana; 0 measured trees near that trunk. Blade: unknown
];
