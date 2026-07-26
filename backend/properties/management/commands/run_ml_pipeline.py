import os
import sys
from pathlib import Path

from django.core.management.base import BaseCommand
from django.conf import settings


class Command(BaseCommand):
    help = 'Run the complete ML pipeline'

    def add_arguments(self, parser):
        parser.add_argument(
            '--source',
            type=str,
            default='postgresql',
            choices=['postgresql', 'csv'],
            help='Data source: postgresql or csv',
        )
        parser.add_argument(
            '--no-save',
            action='store_true',
            help='Do not save local files (CSVs, models). PostgreSQL is always updated.',
        )

    def handle(self, *args, **options):
        # Add ml_pipeline to the path
        ml_pipeline_dir = Path(settings.BASE_DIR).parent / 'ml_pipeline'
        if str(ml_pipeline_dir) not in sys.path:
            sys.path.insert(0, str(ml_pipeline_dir))

        try:
            from main_pipeline import run_pipeline

            self.stdout.write(self.style.SUCCESS('RUNNING ML PIPELINE'))

            run_pipeline(source=options['source'], save_results=not options['no_save'])

            self.stdout.write('')
            self.stdout.write(self.style.SUCCESS('ML PIPELINE COMPLETED'))
            
        except Exception as e:
            self.stdout.write(self.style.ERROR(f'ERROR: {str(e)}'))
            import traceback
            traceback.print_exc()
            raise
