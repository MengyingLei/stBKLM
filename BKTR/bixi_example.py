"""Estimate a location- and day-specific weather coefficient on Montréal BIXI data."""

import torch
from pyBKTR.bktr import BKTRRegressor
from pyBKTR.examples.bixi import BixiData


def main():
    torch.manual_seed(6)
    bixi = BixiData(is_light=True)
    model = BKTRRegressor(
        data_df=bixi.data_df,
        spatial_positions_df=bixi.spatial_positions_df,
        temporal_positions_df=bixi.temporal_positions_df,
        formula='nb_departure ~ 1 + capacity + mean_temp_c + total_precip_mm',
        rank_decomp=2,
        burn_in_iter=20,
        sampling_iter=30,
    )
    model.mcmc_sampling()
    print(model.summary)

    station = bixi.spatial_positions_df.index[0]
    day = bixi.temporal_positions_df.index[0]
    temperature = model.get_beta_summary_df(
        spatial_labels=[station], temporal_labels=[day], feature_labels=['mean_temp_c'],
    )
    print(f'\nTemperature coefficient for {station} on {day} (normalized variables)')
    print(temperature.to_string(index=False))


if __name__ == '__main__':
    main()
