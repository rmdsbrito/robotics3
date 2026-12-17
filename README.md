# robotics3

Nota:
Para evitar conflitos de PATH, todos os ficheiros devem ser corridos da página de entrega

Ficheiros para obter figuras dos relatórios:

- plot_inclinometer.py: Aplica a matemática associada ao inclinometro e testa nos ficheiros escolhidos. Testa também os filtros no primeiros dos ficheiros enunciados em argv

    - cmd: python code/plot_inclinometer.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_gyro.py: Aplica a matemática associada ao giroscópio, para o método da matriz e de dos angulos direto

    - cmd: python code/plot_gyro.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_fusion.py: Aplica a matemática associada ao Filtro Complementar

    - cmd: python code/plot_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_ci_fusion.py: Aplica a matemática associada à Covariance Intersection

    - cmd: python code/plot_ci_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv  

- plot_fusion.py: Aplica a matemática associada à Covariance Intersection

    - cmd: python code/plot_ci_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv  